use mpx_model::{
    Block, BlockKind, InvalidToolResult, Message, ModelRequest, ModelResponse, Protocol,
    ResponseAccumulator, ResponseId, ResultEditError, StreamEvent, ToolArguments, ToolOutput,
    Usage,
};
use serde_json::{Value, json};

#[test]
fn normalized_json_omits_defaults_and_keeps_explicit_values() {
    let mut request = ModelRequest::new("m", [Message::user("hi")]);
    let value = serde_json::to_value(&request).unwrap();
    assert_eq!(
        value,
        json!({
            "model":"m","messages":[{"role":{"value":"user"},"content":[{"type":"text","text":"hi"}]}]
        })
    );
    assert_eq!(
        serde_json::from_value::<ModelRequest>(value).unwrap(),
        request
    );
    assert_eq!(
        serde_json::to_value(Usage::builder().cached_input_tokens(0).build()).unwrap(),
        json!({"cached_input_tokens":0})
    );
    request.parallel_tool_calls = Some(false);
    request.sampling.temperature = Some(0.0);
    let value = serde_json::to_value(&request).unwrap();
    assert_eq!(value["parallel_tool_calls"], json!(false));
    assert_eq!(value["sampling"], json!({"temperature":0.0}));
}

#[test]
fn opaque_responses_effort_label_survives_a_request_without_protocol() {
    let request: ModelRequest = serde_json::from_value(json!({
        "model": "m",
        "reasoning": {
            "extensions": {
                "mpx.wire.responses": {"effort": "future_level"}
            }
        }
    }))
    .unwrap();
    assert_eq!(request.protocol, None);
    assert_eq!(request.reasoning_effort_label(), Some("future_level"));
}

#[test]
fn a_late_stream_id_identifies_the_response_and_its_continuation() {
    let events = json!([
        {"type":"message_start","id":"initial","model":"m","protocol":"interactions"},
        {"type":"response_id","id":"final"},
        {"type":"message_stop","stop_reason":{"value":"end_turn"}}
    ]);
    let decoded: Vec<StreamEvent> = serde_json::from_value(events.clone()).unwrap();
    assert_eq!(json!(decoded), events);
    let response = decoded
        .into_iter()
        .collect::<ResponseAccumulator>()
        .finish()
        .unwrap();
    assert_eq!(response.id, ResponseId::new("final"));
    assert_eq!(json!(response)["id"], "final");
    let next = ModelRequest::builder()
        .model("m")
        .previous_response_id(response.id)
        .build();
    let stored = json!(next);
    assert_eq!(stored, json!({"model":"m", "previous_response_id":"final"}));
    assert_eq!(
        serde_json::from_value::<ModelRequest>(stored).unwrap(),
        next
    );
}

#[test]
fn stored_events_preserve_all_block_kinds_and_response_metadata() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/model-response.json")).unwrap();
    let mut response: ModelResponse = serde_json::from_value(fixture.clone()).unwrap();
    assert_eq!(serde_json::to_value(&response).unwrap(), fixture);
    response.citations = vec![
        mpx_model::Citation::builder()
            .uri("https://example.test/doc")
            .title("Doc")
            .cited_text("excerpt")
            .build(),
    ];
    let blocks: Vec<Block> =
        serde_json::from_str(include_str!("fixtures/content-blocks.json")).unwrap();
    response.content.extend(blocks);
    let stored = serde_json::to_vec(&response.to_stream_events()).unwrap();
    let events: Vec<StreamEvent> = serde_json::from_slice(&stored).unwrap();
    let borrowed = events
        .iter()
        .collect::<ResponseAccumulator>()
        .finish()
        .unwrap();
    let restored = events
        .into_iter()
        .collect::<ResponseAccumulator>()
        .finish()
        .unwrap();
    assert_eq!(restored, response);
    assert_eq!(borrowed, response);
}

#[test]
fn stable_block_json_has_typed_views() {
    use mpx_model::{
        AnnotationSource, ReasoningContent, Replay, SealKind, ToolResultStatus, Traversal,
    };
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/content-blocks.json")).unwrap();
    let blocks: Vec<Block> = serde_json::from_value(fixture.clone()).unwrap();
    assert_eq!(serde_json::to_value(&blocks).unwrap(), fixture);
    for (block, stored) in blocks.iter().zip(fixture.as_array().unwrap()) {
        assert_eq!(json!(block.kind()), stored["type"]);
        assert_eq!(block.kind().to_string(), stored["type"].as_str().unwrap());
    }
    let text = blocks[0].as_text().unwrap();
    let annotation = &text.annotations()[0];
    assert_eq!(
        annotation.source,
        AnnotationSource::Url("https://example.org".into())
    );
    assert_eq!(annotation.span.unwrap().slice(text.text()), Some("🦉"));
    assert_eq!(blocks[0].origin(), Some(Protocol::Responses));
    let reasoning = blocks[1].as_reasoning().unwrap();
    assert_eq!(reasoning.content().parts().1.len(), 2);
    assert_eq!(reasoning.seal().unwrap().kind, SealKind::EncryptedContent);
    assert_eq!(
        blocks[2].as_reasoning().unwrap().content(),
        &ReasoningContent::Redacted
    );
    assert_eq!(
        blocks[3].as_tool_call().unwrap().name.namespace.as_deref(),
        Some("files")
    );
    let result = blocks[4].as_tool_result().unwrap();
    assert_eq!(result.status, ToolResultStatus::Success);
    assert!(matches!(
        &blocks[5].as_tool_result().unwrap().output,
        ToolOutput::Discovery(v) if v.is_empty()
    ));
    assert_eq!(blocks[6].replay(Protocol::Messages), Replay::Native);
    assert_eq!(blocks[6].replay(Protocol::Responses), Replay::Fallback);
    let mut kinds = Vec::new();
    blocks[6].visit(Traversal::Active, &mut |b| kinds.push(b.kind()));
    assert_eq!(kinds, [BlockKind::Native]);
    kinds.clear();
    blocks[6].visit(Traversal::IncludeFallbacks, &mut |b| kinds.push(b.kind()));
    assert_eq!(kinds, [BlockKind::Native, BlockKind::Text]);
    assert!(blocks[7].is_video());
    assert_eq!(
        Protocol::Interactions.file_store(),
        Protocol::GenerateContent.file_store()
    );
}

#[test]
fn tool_exchanges_are_rejected_inside_result_content() {
    for inner in [
        Block::tool_call("inner", "f", "{}"),
        Block::tool_result("inner", ToolOutput::text("ok")),
        Block::tool_result("inner", ToolOutput::Discovery(vec![])),
    ] {
        let err = ToolOutput::content(vec![Block::text("first"), inner.clone()]).unwrap_err();
        assert_eq!(err.index, 1);
        assert_eq!(err.kind, inner.kind());
        let output = json!({"content":[inner]});
        assert!(serde_json::from_value::<ToolOutput>(output).is_err());
    }
}

#[test]
fn malformed_or_ambiguous_tool_payloads_are_rejected() {
    for arguments in [
        json!("{}"),
        json!({"json": "{}", "text": "{}"}),
        json!({"json": {}}),
    ] {
        assert!(serde_json::from_value::<ToolArguments>(arguments).is_err());
    }
    let both = json!({"content": [], "discovery": []});
    assert!(serde_json::from_value::<ToolOutput>(both).is_err());
}

#[test]
fn rejected_edits_preserve_tool_results() {
    let ToolOutput::Content(mut parts) = ToolOutput::text("ok") else {
        unreachable!()
    };
    let original = parts.clone();
    let nested = Block::tool_call("inner", "f", "{}");
    assert!(parts.insert(1, nested.clone()).is_err());
    assert_eq!(
        parts.replace(0, nested.clone()),
        Err(ResultEditError::Nested(InvalidToolResult {
            index: 0,
            kind: BlockKind::ToolCall
        }))
    );
    assert!(parts.replace_all(vec!["new".into(), nested]).is_err());
    assert_eq!(
        parts.replace(1, "bad index"),
        Err(ResultEditError::OutOfBounds { index: 1, len: 1 })
    );
    assert_eq!(parts, original);
    parts.insert(1, "second").unwrap();
    assert_eq!(parts.replace(0, "new").unwrap(), Block::text("ok"));
    assert_eq!(
        parts.into_blocks(),
        [Block::text("new"), Block::text("second")]
    );
}
