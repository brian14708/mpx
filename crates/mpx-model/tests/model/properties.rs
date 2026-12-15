use mpx_model::{
    Block, BlockDelta, CacheWrite, EnumToken, ModelResponse, Protocol, ResponseAccumulator,
    StopReason, StreamEvent, ToolArguments, Usage,
};
use proptest::prelude::*;
use serde_json::json;

proptest! {
    #[test]
    fn canonical_content_survives_json_and_streaming(
        text in ".{0,32}",
        parts in prop::collection::vec(".{0,20}", 0..5),
        custom in any::<bool>(),
        input_tokens in prop::option::of(any::<u64>()),
        writes in prop::collection::vec(0u64..8, 0..4),
        stop_reason in prop_oneof![
            Just(EnumToken::from(StopReason::EndTurn)),
            Just(EnumToken::with_text(StopReason::ToolUse, "tool_calls")),
            Just(EnumToken::unknown("future_stop")),
        ],
    ) {
        let arguments = if custom {
            ToolArguments::text(&text)
        } else {
            ToolArguments::json(&text)
        };
        let summary = parts.into_iter().map(Into::into).collect();
        let blocks = vec![
            Block::text(&text),
            Block::refusal(&text),
            Block::Reasoning(mpx_model::ReasoningBlock::new(text.clone(), summary)),
            Block::tool_call("id", "lookup", arguments),
            Block::tool_result("id", mpx_model::ToolOutput::text(&text)),
            Block::native(
                Protocol::Messages,
                json!({"type": "future", "value": text}),
                vec![Block::text(&text)],
            ),
        ];
        let encoded = serde_json::to_vec(&blocks).unwrap();
        let decoded: Vec<Block> = serde_json::from_slice(&encoded).unwrap();
        prop_assert_eq!(&blocks, &decoded);

        let response = ModelResponse::builder()
            .id("r")
            .model("m")
            .content(decoded)
            .usage(Usage::builder()
                .maybe_input_tokens(input_tokens)
                .output_tokens(0)
                .cache_writes(writes.into_iter().map(|tokens| CacheWrite::new(tokens, None)).collect())
                .build())
            .stop_reason(stop_reason)
            .build();
        prop_assert_eq!(response.output_text(), text);
        let encoded = serde_json::to_vec(&response.to_stream_events()).unwrap();
        let events: Vec<StreamEvent> = serde_json::from_slice(&encoded).unwrap();
        let mut acc = ResponseAccumulator::new();
        for event in &events {
            acc.push_ref(event);
        }
        prop_assert_eq!(acc.incompatible_delta(), None);
        prop_assert_eq!(acc.finish().unwrap(), response);
    }

    #[test]
    fn exact_arguments_are_chunk_independent(
        prefix in prop_oneof![Just(String::new()), Just("{}".to_owned()), ".{1,8}"],
        parts in prop::collection::vec(prop_oneof![Just("{}".to_owned()), ".{0,8}"], 0..8),
    ) {
        let mut acc = ResponseAccumulator::new();
        acc.push(StreamEvent::BlockStart {
            index: 0,
            block: Block::tool_call("a", "f", prefix.clone()),
        });
        // An empty delta must leave even a literal "{}" prefix intact.
        let expected = Block::tool_call("a", "f", prefix + &parts.concat());
        for part in std::iter::once(String::new()).chain(parts) {
            acc.push(StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::ToolArguments(part),
            });
        }
        acc.push(StreamEvent::MessageStop { stop_reason: StopReason::ToolUse.into() });
        prop_assert_eq!(acc.finish().unwrap().content, vec![expected]);
    }

    #[test]
    fn reasoning_signature_is_independent_of_chunk_order(
        chunks in prop::collection::vec(".{0,12}", 0..8),
        position in 0usize..9,
        redact in any::<bool>(),
    ) {
        let seal = mpx_model::ReasoningSeal::new(Protocol::Messages, "signature");
        let mut deltas = chunks.iter().cloned().map(BlockDelta::Reasoning).collect::<Vec<_>>();
        deltas.insert(position.min(chunks.len()), BlockDelta::Seal(Box::new(seal.clone())));
        if redact {
            deltas.push(BlockDelta::Redacted);
            deltas.push(BlockDelta::Reasoning("later".into()));
        }
        let response = deltas.into_iter().map(|delta| StreamEvent::BlockDelta { index: 3, delta })
            .collect::<ResponseAccumulator>().into_partial();
        let block = response.content[0].as_reasoning().unwrap();
        prop_assert_eq!(block.seal(), Some(&seal));
        prop_assert_eq!(block.content().is_redacted(), redact);
        let expected = if redact { String::new() } else { chunks.concat() };
        prop_assert_eq!(block.content().parts().0, expected);
    }
}
