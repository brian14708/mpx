use mpx_model::{CacheWrite, ModelResponse, RefusalCause, StopReason, StreamEvent, Usage};
use rstest::rstest;
use serde_json::json;

#[rstest]
#[case::content_filter("content_filter", RefusalCause::ContentFilter)]
#[case::unspecified("unspecified", RefusalCause::Unspecified)]
fn refusal_stops_serialize_with_their_cause(#[case] label: &str, #[case] cause: RefusalCause) {
    let reason = StopReason::Refusal(cause);
    let response = ModelResponse::builder()
        .id("response")
        .model("m")
        .stop_reason(reason)
        .build();
    let encoded = serde_json::to_value(&response).unwrap();
    let stop = json!({"value":{"refusal":label}});
    assert_eq!(encoded["stop_reason"], stop);
    assert_eq!(
        serde_json::from_value::<ModelResponse>(encoded).unwrap(),
        response
    );

    let encoded = json!({"type": "message_stop", "stop_reason": stop});
    let event = StreamEvent::MessageStop {
        stop_reason: reason.into(),
    };
    assert_eq!(
        serde_json::from_value::<StreamEvent>(encoded.clone()).unwrap(),
        event
    );
    assert_eq!(serde_json::to_value(event).unwrap(), encoded);
}

#[test]
fn usage_updates_replace_reported_counts_and_keep_omitted_counts() {
    let mut usage = Usage::builder().input_tokens(u64::MAX).build();
    for count in [0, 1, 1] {
        usage.apply_update(&Usage::builder().input_tokens(count).build());
        assert_eq!(usage.input_tokens, Some(count));
    }
    usage.apply_update(&Usage::default());
    assert_eq!(usage.input_tokens, Some(1));
}

#[test]
fn cache_write_reports_replace_and_continuations_sum_by_lifetime() {
    let mut usage = Usage::builder()
        .input_tokens(5)
        .cached_input_tokens(3)
        .cache_writes(vec![CacheWrite::new(10, None)])
        .build();
    let split = Usage::builder()
        .cache_writes(vec![
            CacheWrite::new(4, Some(300)),
            CacheWrite::new(6, Some(3600)),
        ])
        .build();
    usage.apply_update(&split);
    usage.apply_update(&split);
    assert_eq!(usage.cache_writes, split.cache_writes);
    assert_eq!(usage.prompt_tokens(), 18);

    let continuation = Usage::builder()
        .cache_writes(vec![
            CacheWrite::new(2, Some(300)),
            CacheWrite::new(1, Some(900)),
            CacheWrite::new(8, None),
        ])
        .build();
    usage.add_segment(&continuation);
    assert_eq!(
        usage.cache_writes,
        [
            CacheWrite::new(6, Some(300)),
            CacheWrite::new(6, Some(3600)),
            CacheWrite::new(1, Some(900)),
            CacheWrite::new(8, None),
        ]
    );
    assert_eq!(usage.prompt_tokens(), 29);
    usage.apply_update(&Usage::default());
    assert_eq!(usage.cache_write_tokens(), 21);
    usage.apply_update(
        &Usage::builder()
            .cache_writes(vec![CacheWrite::new(0, None)])
            .build(),
    );
    assert_eq!(usage.cache_writes, [CacheWrite::new(0, None)]);
    assert_eq!(usage.prompt_tokens(), 8);
}
