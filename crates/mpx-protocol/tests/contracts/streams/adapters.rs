use bytes::Bytes;
use http::{Response, StatusCode, header};
use mpx_protocol::{
    ApiErrorKind, Diagnostics, LossPolicy, ModelResponseBody, Protocol, StreamEvent, Translator,
};
use mpx_tower::transport::{HttpReply as _, HttpTranslator as _};
use serde_json::{Value, json};

use super::{STREAMS, assert_successful_stream, client, wire_stream};
use crate::{body, collect_body, sse_data, sse_frames, sse_json, transcode_sse};

#[tokio::test]
async fn synthesized_streams_never_emit_internal_extra_keys() {
    let translator = Translator::default();
    let cases = [
        (
            Protocol::ChatCompletions,
            json!({"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{
                "index":0,"message":{"role":"assistant","content":"hi","vendor_msg":1},
                "finish_reason":"stop","vendor_choice":2
            }]}),
        ),
        (
            Protocol::GenerateContent,
            json!({"candidates":[{
                "content":{"role":"model","parts":[{"text":"hi"}]},
                "finishReason":"STOP","vendor_candidate":3
            }],"promptFeedback":{"vendor_feedback":4}}),
        ),
    ];
    for (protocol, value) in cases {
        let wire = Response::new(body(value.to_string()));
        let decoded = translator
            .decode_response(wire, protocol)
            .await
            .expect("complete response decodes");
        let encoded = translator
            .encode_response(decoded, &client(protocol, true))
            .await
            .expect("response encodes as a stream");
        let messages = sse_data(&collect_body(encoded.into_body()).await).await;
        assert!(
            messages.iter().all(|message| !message.contains("__mpx")),
            "{protocol}: {messages:?}"
        );
        if protocol == Protocol::ChatCompletions {
            let first: Value = serde_json::from_str(&messages[0]).expect("JSON chunk");
            assert_eq!(first["choices"][0]["vendor_choice"], 2);
            assert_eq!(first["choices"][0]["delta"]["vendor_msg"], 1);
        }
    }
}

#[tokio::test]
async fn gemini_and_messages_streams_omit_responses_part_bookkeeping_without_diagnostics() {
    let translator = Translator::default();
    let responses = STREAMS[1].replace(r#""annotations":[]"#, r#""annotations":[],"logprobs":[]"#);
    let responses = Bytes::from(responses);
    for protocol in [Protocol::GenerateContent, Protocol::Messages] {
        let upstream = wire_stream(vec![Ok(responses.clone())]);
        let decoded = translator
            .decode_response(upstream, Protocol::Responses)
            .await
            .unwrap();
        let diagnostics = decoded.extensions().get::<Diagnostics>().unwrap().clone();
        let output = translator
            .encode_response(decoded, &client(protocol, true))
            .await
            .unwrap();
        let bytes = collect_body(output.into_body()).await;
        assert_successful_stream(protocol, &sse_data(&bytes).await);
        let entries = diagnostics.entries();
        assert!(
            entries.iter().all(|entry| !matches!(
                entry.path.as_str(),
                "stream.content.extra" | "content.text"
            )),
            "{protocol}: {entries:?}"
        );
    }
}

#[tokio::test]
async fn gemini_and_messages_streams_omit_responses_tool_call_bookkeeping_without_diagnostics() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let call = |status, arguments| {
        json!({
            "type":"function_call","id":"fc_1","call_id":"call_1","name":"test",
            "status":status,"arguments":arguments
        })
    };
    let responses = sse_frames(&[
        json!({"type":"response.created","response":{"id":"resp_1","model":"m","status":"in_progress","output":[]}}),
        json!({"type":"response.output_item.added","output_index":0,"item":call("in_progress", "")}),
        json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\"x\":42}"}),
        json!({"type":"response.output_item.done","output_index":0,"item":call("completed", "{\"x\":42}")}),
        json!({"type":"response.completed","response":{"id":"resp_1","model":"m","status":"completed"}}),
    ]);
    let output = transcode_sse(
        &translator,
        Protocol::Responses,
        Protocol::GenerateContent,
        responses.clone(),
        true,
    )
    .await;
    let frames = sse_json(&output).await;
    assert_eq!(
        frames[0]["candidates"][0]["content"]["parts"][0]["functionCall"],
        json!({"id":"call_1","name":"test","args":{"x":42}})
    );

    let output = transcode_sse(
        &translator,
        Protocol::Responses,
        Protocol::Messages,
        responses,
        true,
    )
    .await;
    let frames = sse_json(&output).await;
    assert_eq!(
        frames[1]["content_block"],
        json!({"type":"tool_use","id":"call_1","name":"test","input":{}})
    );
    assert_eq!(frames[2]["delta"]["partial_json"], "{\"x\":42}");
}

#[tokio::test]
async fn buffered_messages_omit_responses_bookkeeping_and_diagnose_content_loss() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let mut response = json!({"id":"resp_1", "model":"m", "status":"completed", "output":[
        {"type":"message", "role":"assistant", "content":[
            {"type":"output_text", "text":"hi", "annotations":[], "logprobs":[]}
        ]},
        {"type":"function_call", "id":"fc_1", "call_id":"call_1", "name":"test",
         "arguments":"{\"x\":42}", "status":"completed"}
    ]});
    let decoded = translator
        .decode_response(
            Response::new(body(response.to_string())),
            Protocol::Responses,
        )
        .await
        .unwrap();
    let output = translator
        .encode_response(decoded, &client(Protocol::Messages, false))
        .await
        .unwrap();
    let value: Value = serde_json::from_slice(&collect_body(output.into_body()).await).unwrap();
    assert_eq!(
        value["content"],
        json!([
            {"type":"text", "text":"hi"},
            {"type":"tool_use", "id":"call_1", "name":"test", "input":{"x":42}}
        ])
    );

    response["output"][0]["content"][0]["annotations"] = json!([{
        "type":"url_citation", "url":"https://example.test", "start_index":0, "end_index":2
    }]);
    let decoded = translator
        .decode_response(
            Response::new(body(response.to_string())),
            Protocol::Responses,
        )
        .await
        .unwrap();
    assert!(matches!(
        translator.encode_response(decoded, &client(Protocol::Messages, false)).await,
        Err(mpx_protocol::Error::LossPolicy { message }) if message.starts_with("content.text:")
    ));
}

#[tokio::test]
async fn gemini_stream_preserves_grounding_metadata_and_safety_ratings() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let gemini = sse_frames(&[
        json!({"responseId":"gem_1","modelVersion":"gemini","candidates":[{
            "index":0,"content":{"role":"model","parts":[{"text":"grounded"}]},"finishReason":"STOP",
            "groundingMetadata":{"webSearchQueries":["example"]},
            "safetyRatings":[{"category":"HARM_CATEGORY_HARASSMENT","probability":"NEGLIGIBLE"}]
        }]}),
    ]);
    let output = transcode_sse(
        &translator,
        Protocol::GenerateContent,
        Protocol::GenerateContent,
        gemini,
        true,
    )
    .await;
    let output = sse_json(&output).await;
    let candidate = &output.last().unwrap()["candidates"][0];
    assert_eq!(
        candidate["groundingMetadata"]["webSearchQueries"],
        json!(["example"])
    );
    assert_eq!(candidate["safetyRatings"][0]["probability"], "NEGLIGIBLE");
}

#[tokio::test]
async fn gemini_stream_keeps_provider_enum_values_and_continues_past_unspecified_feedback() {
    let wire = sse_frames(&[
        json!({"promptFeedback":{"blockReason":"BLOCK_REASON_UNSPECIFIED"}}),
        json!({"candidates":[{
            "index":0,"content":{"role":"model","parts":[{"text":"answer"}]},
            "finishReason":"VENDOR_STOP",
            "safetyRatings":[{"category":"VENDOR_CATEGORY","probability":"VENDOR_PROBABILITY"}]
        }]}),
    ]);
    let output = transcode_sse(
        &Translator::default(),
        Protocol::GenerateContent,
        Protocol::GenerateContent,
        wire,
        true,
    )
    .await;
    let frames = sse_json(&output).await;
    assert!(
        frames
            .iter()
            .any(|frame| frame["candidates"][0]["content"]["parts"][0]["text"] == "answer")
    );
    let final_frame = frames.last().unwrap();
    assert_eq!(
        final_frame["promptFeedback"]["blockReason"],
        "BLOCK_REASON_UNSPECIFIED"
    );
    assert_eq!(final_frame["candidates"][0]["finishReason"], "VENDOR_STOP");
    assert_eq!(
        final_frame["candidates"][0]["safetyRatings"][0]["category"],
        "VENDOR_CATEGORY"
    );
    assert_eq!(
        final_frame["candidates"][0]["safetyRatings"][0]["probability"],
        "VENDOR_PROBABILITY"
    );
}

#[tokio::test]
async fn anthropic_stream_preserves_matched_stop_sequence() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let messages = sse_frames(&[
        json!({"type":"message_start","message":{"id":"msg_1","model":"m","content":[]}}),
        json!({"type":"message_delta","delta":{"stop_reason":"stop_sequence","stop_sequence":"THE_END"},"usage":{"output_tokens":0}}),
        json!({"type":"message_stop"}),
    ]);
    let output = transcode_sse(
        &translator,
        Protocol::Messages,
        Protocol::Messages,
        messages,
        true,
    )
    .await;
    assert!(
        sse_json(&output)
            .await
            .iter()
            .any(|frame| frame["delta"]["stop_sequence"] == "THE_END")
    );
}

#[tokio::test]
async fn chat_stream_rejects_done_without_output_or_finish_reason() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let chat = sse_frames(&[
        json!({"id":"chat_1","model":"m","choices":[{"index":0,"delta":{"role":"assistant"}}]}),
    ]) + "data: [DONE]\n\n";
    let output = transcode_sse(
        &translator,
        Protocol::ChatCompletions,
        Protocol::ChatCompletions,
        chat,
        true,
    )
    .await;
    let output = std::str::from_utf8(&output).unwrap();
    assert!(output.contains("without output or a finish reason"));
    assert!(!output.contains("\"finish_reason\":\"stop\""));
}

#[tokio::test]
async fn strict_chat_stream_rejects_multiple_choices() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let chat = sse_frames(&[json!({"id":"chat_1","model":"m","choices":[
        {"index":0,"delta":{"content":"first"},"finish_reason":"stop"},
        {"index":1,"delta":{"content":"second"},"finish_reason":"stop"}
    ]})]);
    let output = transcode_sse(
        &translator,
        Protocol::ChatCompletions,
        Protocol::ChatCompletions,
        chat,
        true,
    )
    .await;
    let output = std::str::from_utf8(&output).unwrap();
    assert!(output.contains("only one choice"));
}

#[tokio::test]
async fn chat_stream_requires_a_finish_reason_or_done_even_with_usage() {
    let frames = sse_frames(&[
        json!({"id":"x","choices":[{"index":0,"delta":{"content":"hello"}}]}),
        json!({"id":"x","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}),
    ]);
    let translator = Translator::default();
    for streaming in [false, true] {
        let request = crate::request(
            "/v1/messages",
            &json!({
                "model":"m","messages":[{"role":"user","content":"hello"}],"stream":streaming
            }),
        );
        let upstream = wire_stream(vec![Ok(Bytes::copy_from_slice(frames.as_bytes()))]);
        let prepared = translator
            .translate_http_request(request, Protocol::ChatCompletions)
            .unwrap();
        let response = prepared.reply.translate(upstream).await.unwrap();
        let status = response.status();
        let bytes = collect_body(response.into_body()).await;
        if streaming {
            assert_eq!(status, StatusCode::OK);
            let events = sse_json(&bytes).await;
            assert!(events.iter().any(|event| event["type"] == "error"));
            assert!(!events.iter().any(|event| event["type"] == "message_stop"));
        } else {
            assert_eq!(status, StatusCode::BAD_GATEWAY);
            let response: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(response["type"], "error");
        }
    }
}

#[tokio::test]
async fn chat_choice_indexes_follow_one_choice_across_frames() {
    let frames = sse_frames(&[
        json!({"id":"x","choices":[{"delta":{"role":"assistant"}}]}),
        json!({"id":"x","choices":[{"index":1.0,"delta":{"content":"H"}}]}),
        json!({"id":"x","choices":[{"index":"1","delta":{"content":"e"}},{"index":0,"delta":{"content":"other"}}]}),
        json!({"id":"x","choices":[{"index":null,"delta":{"content":"l"}}]}),
        json!({"id":"x","choices":[{"index":{},"delta":{"content":"l"}}]}),
        json!({"id":"x","choices":[{"index":1,"delta":{"content":"o"},"finish_reason":"stop"},
            {"index":0,"finish_reason":"length"}]}),
    ]);
    let bytes = transcode_sse(
        &Translator::default(),
        Protocol::ChatCompletions,
        Protocol::Messages,
        frames,
        false,
    )
    .await;
    let response: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(response["content"][0]["text"], "Hello");
    assert_eq!(response["stop_reason"], "end_turn");
}

#[tokio::test]
async fn context_overflow_errors_are_normalized() {
    let translator = Translator::default();
    for (protocol, status, payload) in [
        (
            Protocol::ChatCompletions,
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"This model's maximum context length is 8192 tokens.","type":"invalid_request_error","code":"context_length_exceeded"}}"#,
        ),
        (
            Protocol::Responses,
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"This model's maximum context length is 8192 tokens","type":"invalid_request_error"}}"#,
        ),
        (
            Protocol::Messages,
            StatusCode::BAD_REQUEST,
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}"#,
        ),
        (
            Protocol::GenerateContent,
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":400,"message":"The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}"#,
        ),
        (
            Protocol::Interactions,
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"invalid_request","message":"The input token count exceeds the maximum number of tokens allowed."}}"#,
        ),
        (
            Protocol::ChatCompletions,
            StatusCode::PAYLOAD_TOO_LARGE,
            r#"{"error":{"message":"request too large"}}"#,
        ),
    ] {
        let upstream = Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "application/json")
            .body(body(payload))
            .unwrap();
        let decoded = translator
            .decode_response(upstream, protocol)
            .await
            .unwrap();
        let ModelResponseBody::Error(error) = decoded.body() else {
            panic!("{protocol}: expected an error");
        };
        assert_eq!(
            error.kind,
            ApiErrorKind::ContextLengthExceeded,
            "{protocol}"
        );
    }

    let frames = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt is too long\"}}\n\n";
    let upstream = Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(body(frames))
        .unwrap();
    let decoded = translator
        .decode_response(upstream, Protocol::Messages)
        .await
        .unwrap();
    let ModelResponseBody::Stream(events) = decoded.into_body() else {
        panic!("expected a stream");
    };
    let events = events.into_events().await.unwrap();
    assert!(events.iter().any(|event| matches!(
        event,
        StreamEvent::Error { error } if error.kind == ApiErrorKind::ContextLengthExceeded
    )));
}

#[tokio::test]
async fn responses_preserves_interleaved_message_parts_and_tool_arguments() {
    let translator = Translator::builder()
        .loss_policy(LossPolicy::Reject)
        .build();
    let output = transcode_sse(
        &translator,
        Protocol::Responses,
        Protocol::Responses,
        include_str!("../fixtures/responses_interleaved.sse"),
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
