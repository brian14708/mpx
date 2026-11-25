use mpx_protocol::{LossPolicy, Protocol, Translator};
use serde_json::{Value, json};

use super::{sse_frames, sse_json, transcode_sse};

#[tokio::test]
async fn responses_preserves_interleaved_message_parts_and_tool_arguments() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let output = transcode_sse(
        &translator,
        Protocol::Responses,
        Protocol::Responses,
        include_str!("fixtures/responses_interleaved.sse"),
        true,
    )
    .await;
    let output = sse_json(&output).await;
    let result = &output.last().unwrap()["response"]["output"];
    assert_eq!(result.as_array().unwrap().len(), 2);
    assert_eq!(result[0]["id"], "msg_1");
    assert_eq!(result[0]["content"][0]["text"], "one");
    assert_eq!(result[0]["content"][1]["text"], "two");
    assert_eq!(result[1]["arguments"], "{}");
    assert!(
        output
            .iter()
            .any(|event| event["content_index"] == 1 && event["delta"] == "wo")
    );
}

#[tokio::test]
async fn responses_terminal_only_tool_arguments_are_not_prefixed_by_placeholder() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let call = |arguments: &str| json!({"type":"function_call","id":"fc_1","call_id":"call_1","name":"test","arguments":arguments});
    for arguments in [r#"{"query":"x"}"#, "{}"] {
        let native = sse_frames(&[
            json!({"type":"response.created","response":{"id":"resp_1","model":"m"}}),
            json!({"type":"response.completed","response":{
                "id":"resp_1","model":"m","status":"completed","output":[call(arguments)],"usage":null
            }}),
        ]);
        let output = transcode_sse(
            &translator,
            Protocol::Responses,
            Protocol::Responses,
            native,
            true,
        )
        .await;
        let output = sse_json(&output).await;
        let streamed: String = output
            .iter()
            .filter(|event| event["type"] == "response.function_call_arguments.delta")
            .filter_map(|event| event["delta"].as_str())
            .collect();
        let done = output
            .iter()
            .find(|event| event["type"] == "response.function_call_arguments.done")
            .expect("arguments are completed");
        assert_eq!(done["arguments"], arguments);
        if arguments != "{}" {
            assert_eq!(streamed, arguments);
        }
        let result = &output.last().unwrap()["response"]["output"];
        assert_eq!(result[0]["arguments"], arguments);
    }
}

#[tokio::test]
async fn responses_recovers_terminal_only_output_and_retains_filter_outcomes() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let native = sse_frames(&[json!({"type":"response.incomplete","response":{
        "id":"resp_1","model":"m","status":"incomplete","incomplete_details":{"reason":"content_filter"},
        "output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"visible","annotations":[]}]}],
        "usage":null
    }})]);
    let output = transcode_sse(
        &translator,
        Protocol::Responses,
        Protocol::Responses,
        native,
        true,
    )
    .await;
    let frames = sse_json(&output).await;
    let terminal = frames.last().unwrap();
    assert_eq!(terminal["type"], "response.incomplete");
    assert_eq!(
        terminal["response"]["output"][0]["content"][0]["text"],
        "visible"
    );
    assert_eq!(
        terminal["response"]["incomplete_details"]["reason"],
        "content_filter"
    );
    let chat = sse_frames(&[
        json!({"id":"chat_1","model":"m","choices":[{"index":0,"delta":{"content":"visible"},"finish_reason":"content_filter"}]}),
    ]);
    let output = transcode_sse(
        &Translator::default(),
        Protocol::ChatCompletions,
        Protocol::Responses,
        chat,
        true,
    )
    .await;
    assert_eq!(
        sse_json(&output).await.last().unwrap()["type"],
        "response.incomplete"
    );
}

#[tokio::test]
async fn generated_responses_outputs_follow_item_and_refusal_schemas() {
    let translator = Translator::default();
    let chat = sse_frames(&[
        json!({"id":"chat_1","model":"m","choices":[{"index":0,"delta":{"refusal":"declined"},"finish_reason":"stop"}]}),
    ]);
    let output = transcode_sse(
        &translator,
        Protocol::ChatCompletions,
        Protocol::Responses,
        chat.clone(),
        true,
    )
    .await;
    let output = sse_json(&output).await;
    let refusal = output
        .iter()
        .find(|frame| frame["type"] == "response.refusal.done")
        .unwrap();
    assert_eq!(refusal["refusal"], "declined");
    let output = transcode_sse(
        &translator,
        Protocol::ChatCompletions,
        Protocol::Responses,
        chat,
        false,
    )
    .await;
    let output: Value = serde_json::from_slice(&output).unwrap();
    assert!(
        output["output"][0]["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("msg_"))
    );
}
