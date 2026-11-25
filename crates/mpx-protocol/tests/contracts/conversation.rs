use ::http::{Response as HttpResponse, StatusCode, header};
use bytes::Bytes;
use futures_util::FutureExt as _;
use mpx_protocol::{
    ApiError, ApiErrorKind, CallOutcome, CallRecord, CallTokens, ContentBlock, Continuation,
    Message, ModelRequest, ModelResponse, ModelResponseBody, PreparedCall, Protocol, Role,
    StopReason, Translator,
    conversation::{Call, ConversationError, ConversationGraph},
};
use serde_json::json;

use super::{body, sse_frames};

fn request(messages: Vec<Message>, previous: Option<&str>) -> ModelRequest {
    let mut request = ModelRequest::builder()
        .model("model")
        .messages(messages)
        .build();
    request.continuation = previous.map(|id| {
        Continuation::builder()
            .previous_response_id(id.into())
            .build()
    });
    request
}

fn response(id: &str, text: &str) -> ModelResponse {
    ModelResponse::builder()
        .id(id)
        .model("model")
        .content(vec![ContentBlock::text(text)])
        .build()
}

fn record(id: &str, sequence: u64, request: ModelRequest, outcome: CallOutcome) -> CallRecord {
    CallRecord::builder()
        .id(id)
        .sequence(sequence)
        .request(request)
        .outcome(outcome)
        .build()
}

#[test]
fn incremental_and_restored_graphs_recover_branched_requests() {
    let user = Message::text(Role::User, "weather");
    let initial = request(vec![user.clone()], None);
    let tool = ContentBlock::tool_call("tool_1", "weather", r#"{ "city": "Oakland" }"#);
    let reply = Message::builder()
        .role(Role::Assistant)
        .content(vec![tool])
        .build();
    let first = record(
        "first",
        1,
        initial.clone(),
        CallOutcome::Complete {
            response: response("resp_1", "upstream projection"),
            reply: Some(reply.clone()),
        },
    );
    let resample = record(
        "resample",
        2,
        initial,
        CallOutcome::complete(response("resp_2", "clear")),
    );
    let result = Message::builder()
        .role(Role::Tool)
        .content(vec![ContentBlock::ToolResult {
            call_id: "tool_1".into(),
            name: Some("weather".to_owned()),
            content: vec![ContentBlock::text("raining")],
            discovered_tools: None,
            is_error: false,
            extra: None,
        }])
        .build();
    let continued = request(vec![result.clone()], Some("resp_1"));
    let final_call = record(
        "final",
        3,
        continued.clone(),
        CallOutcome::complete(response("resp_3", "rain")),
    );
    let inline = record(
        "inline",
        4,
        request(vec![user, reply, result], None),
        CallOutcome::complete(response("resp_4", "rain")),
    );

    let mut live = ConversationGraph::new();
    assert!(live.record(final_call.clone()).unwrap());
    assert_eq!(
        live.history("final")
            .unwrap()
            .external_parent
            .unwrap()
            .as_str(),
        "resp_1"
    );
    for call in [&first, &resample, &inline] {
        assert!(live.record(call.clone()).unwrap());
    }
    assert!(!live.record(inline.clone()).unwrap());

    let restored =
        ConversationGraph::from_records([inline.clone(), final_call, resample, first, inline])
            .unwrap();
    assert_eq!(live.nodes(), restored.nodes());
    assert!(live.calls().eq(restored.calls()));
    assert_eq!(live.request("final"), Some(&continued));
    let first = live.call("first").unwrap();
    let resample = live.call("resample").unwrap();
    let continued = live.call("final").unwrap();
    let inline = live.call("inline").unwrap();
    assert_eq!(first.input, resample.input);
    assert_ne!(first.output, resample.output);
    assert_eq!(continued.output, inline.output);
    assert_ne!(continued.record.request, inline.record.request);
    let history = live.history("final").unwrap();
    assert!(history.external_parent.is_none());
    assert_eq!(history.messages.len(), 3);
    let link = live
        .tool_call_for_result(history.messages[2].id, 0)
        .unwrap();
    assert_eq!(Some(link.message), first.output);

    let serialized = serde_json::to_vec(&live).unwrap();
    let round_trip: ConversationGraph = serde_json::from_slice(&serialized).unwrap();
    assert_eq!(live.nodes(), round_trip.nodes());
    assert!(live.calls().eq(round_trip.calls()));
    let round_trip_call: Call =
        serde_json::from_value(serde_json::to_value(inline).unwrap()).unwrap();
    assert_eq!(&round_trip_call, inline);
}

#[test]
fn ambiguous_and_cyclic_response_references_stay_external() {
    let mut graph = ConversationGraph::new();
    let initial = request(vec![Message::text(Role::User, "hello")], None);
    graph
        .record(record(
            "first",
            1,
            initial.clone(),
            CallOutcome::complete(response("shared", "one")),
        ))
        .unwrap();
    graph
        .record(record(
            "follow",
            2,
            request(vec![], Some("shared")),
            CallOutcome::complete(response("followed", "three")),
        ))
        .unwrap();
    assert!(graph.history("follow").unwrap().external_parent.is_none());
    graph
        .record(record(
            "collision",
            3,
            initial,
            CallOutcome::complete(response("shared", "two")),
        ))
        .unwrap();
    assert_eq!(
        graph
            .history("follow")
            .unwrap()
            .external_parent
            .unwrap()
            .as_str(),
        "shared"
    );

    let cycle = ConversationGraph::from_records([
        record(
            "left",
            1,
            request(vec![], Some("right")),
            CallOutcome::complete(response("left", "1")),
        ),
        record(
            "right",
            2,
            request(vec![], Some("left")),
            CallOutcome::complete(response("right", "2")),
        ),
    ])
    .unwrap();
    assert_eq!(
        cycle
            .history("left")
            .unwrap()
            .external_parent
            .unwrap()
            .as_str(),
        "right"
    );
    assert_eq!(
        cycle
            .history("right")
            .unwrap()
            .external_parent
            .unwrap()
            .as_str(),
        "left"
    );
}

#[test]
fn call_serde_retains_decoded_request_flags_and_partial_outcomes() {
    let wire = ::http::Request::post("/v1/chat/completions").body(Bytes::from_static(
        br#"{"model":"model","messages":[{"role":"user","content":"hello"}],"max_tokens":42,"stream":true,"stream_options":{"include_usage":true}}"#,
    )).unwrap();
    let request = Translator::default()
        .decode_request(wire)
        .unwrap()
        .into_body();
    let mut partial = response("partial", "part");
    partial.stop_reason = StopReason::Incomplete;
    let mut partial = record(
        "same",
        1,
        request.clone(),
        CallOutcome::Interrupted {
            partial: Some(partial),
            error: None,
        },
    );
    partial.tokens = Some(
        CallTokens::builder()
            .prompt_ids(vec![11, 12])
            .sampled_ids(vec![21])
            .prompt_message_indices(vec![None, Some(0)])
            .sampled_block_indices(vec![Some(0)])
            .build(),
    );
    let serialized = serde_json::to_string(&partial).unwrap();
    let decoded: CallRecord = serde_json::from_str(&serialized).unwrap();
    assert_eq!(decoded, partial);
    let mut graph = ConversationGraph::from_records([decoded]).unwrap();
    assert_eq!(graph.request("same"), Some(&request));
    assert!(graph.call("same").unwrap().output.is_none());
    let error = record(
        "same",
        2,
        request,
        CallOutcome::Error {
            error: ApiError::new(ApiErrorKind::Upstream, "failed"),
        },
    );
    assert!(matches!(
        graph.record(error.clone()),
        Err(ConversationError::ConflictingCall { .. })
    ));
    assert_eq!(graph.call("same").unwrap().record, partial);
    assert!(ConversationGraph::from_records([partial, error]).is_err());
}

#[tokio::test]
async fn translator_finishes_buffered_calls_and_keeps_edits_and_errors() {
    let translator = Translator::default();
    let request = translator
        .decode_request(super::request(
            "/v1/chat/completions",
            &json!({"model":"m","messages":[{"role":"user","content":"hello"}]}),
        ))
        .unwrap();
    let PreparedCall {
        wire,
        reply: pending,
    } = translator
        .encode_call(&request, Protocol::Responses, "first", 1)
        .unwrap();
    assert_eq!(wire.uri().path(), "/v1/responses");
    assert_eq!(pending.upstream_endpoint().protocol(), Protocol::Responses);
    let mut decoded = pending.decode(HttpResponse::new(body(
        json!({"id":"resp-1","model":"m","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}]}).to_string(),
    ))).await.unwrap();
    let ModelResponseBody::Complete(response) = decoded.response.body_mut() else {
        panic!("expected buffered response");
    };
    response.content = vec![ContentBlock::text("edited")];
    let translated = decoded.encode().await.unwrap();
    assert!(translated.response().status().is_success());
    let (response, completion) = translated.into_parts();
    let record = completion.now_or_never().expect("buffered record is ready");
    let graph = ConversationGraph::from_records([record]).unwrap();
    assert_eq!(graph.request("first"), Some(request.body()));
    let output = graph.call("first").unwrap().output.unwrap();
    assert_eq!(
        graph.node(output).unwrap().message.content,
        [ContentBlock::text("edited")]
    );
    assert!(response.status().is_success());

    let prepared = translator
        .encode_call(&request, Protocol::Responses, "second", 2)
        .unwrap();
    let response = HttpResponse::builder()
        .status(StatusCode::TOO_MANY_REQUESTS)
        .body(body(
            r#"{"error":{"code":"rate_limit_exceeded","message":"try again"}}"#,
        ))
        .unwrap();
    let (response, completion) = prepared
        .reply
        .translate(response)
        .await
        .unwrap()
        .into_parts();
    let record = completion.now_or_never().expect("buffered record is ready");
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(
        matches!(record.outcome, CallOutcome::Error { error } if error.kind == ApiErrorKind::RateLimit)
    );
    let prepared = translator
        .encode_call(&request, Protocol::Responses, "third", 3)
        .unwrap();
    let failure = prepared
        .reply
        .translate(HttpResponse::new(body("bad JSON")))
        .await
        .unwrap_err();
    assert_eq!(failure.record.id, "third");
    assert!(matches!(failure.record.outcome, CallOutcome::Error { .. }));
}

#[tokio::test]
async fn translator_finishes_streaming_calls_on_eof_or_drop() {
    let translator = Translator::default();
    let request = translator
        .decode_request(super::request(
            "/v1/responses",
            &json!({"model":"m","input":"hello","stream":true}),
        ))
        .unwrap();
    let frames = [
        json!({"type":"response.created","response":{"id":"resp-1","model":"m"}}),
        json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg-1","role":"assistant"}}),
        json!({"type":"response.content_part.added","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}}),
        json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"hello"}),
        json!({"type":"response.completed","response":{"id":"resp-1","model":"m","output":[{"type":"message","id":"msg-1","role":"assistant","content":[{"type":"output_text","text":"hello"}]}]}}),
    ];
    for count in [frames.len() - 1, frames.len()] {
        let prepared = translator
            .encode_call(&request, Protocol::Responses, "stream", 1)
            .unwrap();
        let response = HttpResponse::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(body(sse_frames(&frames[..count])))
            .unwrap();
        let (response, mut completion) = prepared
            .reply
            .translate(response)
            .await
            .unwrap()
            .into_parts();
        assert!((&mut completion).now_or_never().is_none());
        let wire = super::collect_body(response.into_body()).await;
        assert!(std::str::from_utf8(&wire).unwrap().contains("hello"));
        let record = completion.await;
        assert_eq!(&record.request, request.body());
        match record.outcome {
            CallOutcome::Complete { response, .. } => {
                assert_eq!(count, frames.len());
                assert_eq!(response.id, "resp-1");
                assert!(
                    matches!(&response.content[0], ContentBlock::Text { text, .. } if text == "hello")
                );
            }
            CallOutcome::Interrupted {
                partial: Some(response),
                error: Some(error),
            } => {
                assert_eq!(count, frames.len() - 1);
                assert_eq!(error.kind, ApiErrorKind::Interrupted);
                assert_eq!(response.stop_reason, StopReason::Incomplete);
                assert!(
                    matches!(&response.content[0], ContentBlock::Text { text, .. } if text == "hello")
                );
            }
            outcome => panic!("unexpected outcome: {outcome:?}"),
        }
    }
    let prepared = translator
        .encode_call(&request, Protocol::Responses, "cancelled", 2)
        .unwrap();
    let response = HttpResponse::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(body(sse_frames(&frames)))
        .unwrap();
    let (response, completion) = prepared
        .reply
        .translate(response)
        .await
        .unwrap()
        .into_parts();
    drop(response);
    let record = completion.await;
    assert!(matches!(
        record.outcome,
        CallOutcome::Interrupted {
            partial: None,
            error: None
        }
    ));
}
