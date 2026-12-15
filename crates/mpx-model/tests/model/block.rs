use mpx_model::{
    AnnotationSource, Block, BlockDelta, BlockMut, InvalidReasoning, ModelResponse, NativeBlock,
    Protocol, ReasoningBlock, ReasoningContent, ReasoningSeal, ResponseAccumulator, SealKind,
    StopReason, StreamError, StreamEvent, TextAnnotation, TextBlock, TextSpan, ToolCallBlock,
    ToolOutput, Traversal,
};
use serde_json::json;

#[test]
fn failed_payload_conversion_returns_the_edited_block() {
    let mut block = Block::from(TextBlock::new("hello"));
    block
        .as_text_mut()
        .unwrap()
        .edit_clearing_spans(|text| text.push('!'));
    assert!(block.as_json().is_none());
    let recovered = block.into_json().unwrap_err();
    assert_eq!(TextBlock::try_from(recovered).unwrap().text(), "hello!");
}

#[test]
fn editing_visits_tool_results_and_inactive_fallbacks() {
    let call = ToolCallBlock::new("c", "read", json!({}));
    let result = call.result(ToolOutput::content(vec!["nested".into()]).unwrap());
    let mut response = ModelResponse::default();
    response.push(call);
    response.push(result);
    response.push(
        NativeBlock::new(Protocol::Messages, json!({})).with_fallback(vec!["fallback".into()]),
    );
    let mut visited = Vec::new();
    response.visit_blocks_mut(|part| {
        if let BlockMut::Text(text) = part {
            visited.push(text.text().to_owned());
            text.edit_clearing_spans(|s| s.push('!'));
        }
    });
    assert_eq!(visited, ["nested", "fallback"]);
    let mut seen = Vec::new();
    for block in &response.content {
        block.visit(Traversal::Active, &mut |b| {
            if let Some(text) = b.as_text() {
                seen.push(text.text().to_owned());
            }
        });
    }
    assert_eq!(seen, ["nested!"]);
    assert_eq!(response.content[1].result_call_id(), Some("c"));
}

#[test]
fn reject_ambiguous_stored_blocks_before_normalization() {
    for raw in [
        r#"{"type":"text","text":"a","text":"b"}"#,
        r#"{"type":"text","text":"a","extra":{}}"#,
        r#"{"type":"text","text":"a","type":"json"}"#,
        r#"{"type":"reasoning","visibility":"visible"}"#,
        r#"{"type":"reasoning","visibility":"visible","text":"x","seal":{"protocol":"messages","kind":"redacted_content","value":"secret"}}"#,
        r#"{"type":"reasoning","visibility":"redacted","text":""}"#,
        r#"{"type":"reasoning","visibility":"omitted","summary":[]}"#,
        r#"{"type":"reasoning","content":"omitted"}"#,
        r#"{"type":"tool_result","call_id":"c","content":[],"discovery":[]}"#,
        r#"{"type":"tool_result","call_id":"c","content":[],"content":[]}"#,
        r#"{"type":"tool_result","call_id":"c","content":[],"discovery":null}"#,
        r#"{"type":"tool_result","call_id":"c","output":{"content":[]}}"#,
        r#"{"type":"tool_result","call_id":"c"}"#,
        r#"{"type":"tool_result","call_id":"c","content":[{"type":"tool_call","id":"c","name":{"local":"f"},"arguments":{"json":"{}"}}]}"#,
    ] {
        assert!(serde_json::from_str::<Block>(raw).is_err(), "{raw}");
    }
}

#[test]
fn seal_changes_preserve_visibility() {
    let mut hidden = ReasoningSeal::new(Protocol::Messages, "opaque");
    hidden.kind = SealKind::RedactedContent;
    let mut block = ReasoningBlock::visible("thinking");
    assert_eq!(
        block.set_seal(Some(Box::new(hidden.clone()))),
        Err(InvalidReasoning::RedactedSeal)
    );
    assert!(block.seal().is_none());
    assert_eq!(block.content().parts().0, "thinking");
    block.edit_visible(|text, _| text.clear());
    assert_eq!(block.content(), &ReasoningContent::Omitted);
    let mut redacted = ReasoningBlock::redacted(Some(hidden));
    assert!(
        redacted
            .edit_visible(|_, _| panic!("hidden content opened"))
            .is_none()
    );
}

fn citation(start: usize, end: usize) -> TextAnnotation {
    TextAnnotation::new(Protocol::Responses, AnnotationSource::Document(0))
        .with_span(TextSpan { start, end })
}

#[test]
fn spans_validate_at_completion_and_on_edit() {
    let mut part = TextBlock::new("🦉e\u{301}");
    part.set_annotations(vec![citation(1, 3), citation(3, 3)])
        .unwrap();
    assert_eq!(
        part.annotations()[0].span.unwrap().slice(part.text()),
        Some("e\u{301}")
    );
    assert_eq!(
        part.annotations()[1].span.unwrap().slice(part.text()),
        Some("")
    );
    for invalid in [citation(2, 1), citation(0, 4)] {
        assert!(part.set_annotations(vec![invalid]).is_err());
        assert_eq!(part.annotations().len(), 2);
    }
    part.edit_clearing_spans(String::clear);
    assert!(part.annotations().iter().all(|a| a.span.is_none()));
    let stream = |end| {
        [
            StreamEvent::BlockStart {
                index: 9,
                block: Block::text(""),
            },
            StreamEvent::BlockDelta {
                index: 9,
                delta: BlockDelta::Annotation(citation(0, end)),
            },
            StreamEvent::BlockDelta {
                index: 9,
                delta: BlockDelta::Text("🦉".into()),
            },
            StreamEvent::BlockStop { index: 9 },
            StreamEvent::MessageStop {
                stop_reason: StopReason::EndTurn.into(),
            },
        ]
        .into_iter()
        .collect::<ResponseAccumulator>()
    };
    assert!(stream(1).finish().is_ok());
    assert!(
        matches!(stream(2).finish(), Err(StreamError::InvalidAnnotation { block: 0, source }) if source.length == 1)
    );
    assert!(
        stream(2).into_partial().content[0]
            .as_text()
            .unwrap()
            .annotations()[0]
            .span
            .is_none()
    );
}

#[test]
fn pending_annotations_are_moved_only_when_the_whole_list_fits() {
    let mut part = TextBlock::new("🦉");
    part.set_annotations(vec![citation(0, 1)]).unwrap();
    let mut pending = vec![citation(0, 1), citation(1, 3)];
    let before = part.clone();
    let error = part.take_annotations(&mut pending).unwrap_err();
    assert_eq!((error.index, error.length), (1, 1));
    assert_eq!(part, before);
    assert_eq!(pending, [citation(0, 1), citation(1, 3)]);

    part.edit_clearing_spans(|text| text.push_str("e\u{301}"));
    part.take_annotations(&mut pending).unwrap();
    assert_eq!(pending, []);
    assert_eq!(part.annotations(), [citation(0, 1), citation(1, 3)]);
}

#[test]
fn redaction_discards_streamed_text_without_losing_the_seal() {
    let seal = ReasoningSeal::new(Protocol::GenerateContent, "signature");
    let mut part = ReasoningBlock::omitted().with_seal(seal.clone()).unwrap();
    assert!(part.append_text(""));
    assert_eq!(part.content(), &ReasoningContent::Omitted);
    assert!(part.append_text("visible"));
    assert_eq!(part.content().parts().0, "visible");
    part.redact();
    assert!(!part.append_text("withheld"));
    assert!(!part.append_text(""));
    assert_eq!(part.content(), &ReasoningContent::Redacted);
    assert_eq!(part.seal(), Some(&seal));
}

#[test]
fn stream_starts_preserve_positioned_text_and_argument_encoding() {
    use mpx_model::ToolArguments;
    let mut part = TextBlock::new("🦉");
    part.set_annotations(vec![citation(0, 1)]).unwrap();
    let annotated = Block::Text(part);
    assert_eq!(annotated.clone().into_stream_block(), (annotated, None));
    for args in [ToolArguments::json("{}"), ToolArguments::text("{}")] {
        let (start, delta) = Block::tool_call("id", "f", args.clone()).into_stream_block();
        let empty = &start.as_tool_call().unwrap().arguments;
        assert_eq!(empty.as_str(), "");
        assert_eq!(empty.is_text(), args.is_text());
        assert_eq!(delta, Some(BlockDelta::ToolArguments("{}".into())));
    }
}

#[test]
fn completed_text_preserves_sources_and_removes_only_invalid_positions() {
    let annotations = vec![
        citation(0, 1),
        citation(2, 1),
        citation(1, 2),
        citation(3, 4),
    ];
    let part = TextBlock::new("🦉!").with_annotations_clearing_invalid_spans(annotations);
    let spans: Vec<_> = part.annotations().iter().map(|a| a.span).collect();
    assert_eq!(
        spans,
        [citation(0, 1).span, None, citation(1, 2).span, None]
    );
    assert!(
        part.annotations()
            .iter()
            .all(|a| a.source == AnnotationSource::Document(0))
    );
}
