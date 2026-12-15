use crate::codec_test_support::{frames, json_body, json_frames, reply_json, sse_body};
use http::{Response as HttpResponse, header};
use serde_json::json;

use crate::test_support::{request, strict_transcoder, translate};
use crate::{ClientContext, CodecContext, Endpoint, Transcoder};
use mpx_model::{Block, DiagnosticKind, Extensions, MediaSource, Protocol, StreamEvent};

#[test]
fn interactions_continuation_uses_native_id_and_preserves_tool_results() {
    let transcoder = Transcoder::default();
    let native = json!({
        "model": "gemini-3.8-flash",
        "previous_interaction_id": "int_1",
        "store": true,
        "input": { "type": "function_result", "call_id": "fc_1", "result": "52°F" }
    });
    let mut decoded = transcoder
        .decode_json_request(request("/v1/interactions", &native))
        .expect("tool continuation decodes");
    assert_eq!(
        decoded.body().previous_response_id.as_ref().unwrap(),
        "int_1"
    );
    assert_eq!(
        decoded
            .body()
            .extensions
            .wire_field(Protocol::Interactions, "store"),
        Some(&json!(true))
    );
    assert!(matches!(
        &decoded.body().messages[0].content[0],
        Block::ToolResult(mpx_model::ToolResultBlock{call_id,..}) if call_id.as_str() == "fc_1"
    ));
    assert!(
        transcoder
            .encode_request(&decoded, Protocol::Responses)
            .is_err()
    );
    decoded.body_mut().stream = true;
    let encoded = transcoder
        .encode_request(&decoded, Protocol::Interactions)
        .expect("native continuation encodes");
    assert_eq!(encoded.wire.headers()[header::ACCEPT], "text/event-stream");
    let actual = crate::test_support::wire_json(&encoded);
    let mut expected = native;
    expected["stream"] = json!(true);
    expected["input"] = json!([{"type":"function_result","call_id":"fc_1",
        "result":[{"type":"text","text":"52°F"}]}]);
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn interactions_reasoning_and_function_argument_deltas_survive_buffering() {
    let transcoder = Transcoder::default();
    let fixture = [
        crate::sse::named(
            "",
            r#"{"event_type":"interaction.created","interaction":{"id":"int_1","status":"in_progress"}}"#,
        ),
        crate::sse::named(
            "",
            r#"{"event_type":"step.start","index":2,"step":{"type":"thought"}}"#,
        ),
        crate::sse::named(
            "",
            r#"{"event_type":"step.delta","index":2,"delta":{"type":"thought_signature","signature":"opaque"}}"#,
        ),
        crate::sse::named("", r#"{"event_type":"step.stop","index":2}"#),
        crate::sse::named(
            "",
            r#"{"event_type":"step.start","index":5,"step":{"type":"function_call","id":"fc_1","name":"weather","arguments":{}}}"#,
        ),
        crate::sse::named(
            "",
            r#"{"event_type":"step.delta","index":5,"delta":{"type":"arguments_delta","arguments":"{\"city\":"}}"#,
        ),
        crate::sse::named(
            "",
            r#"{"event_type":"step.delta","index":5,"delta":{"type":"arguments_delta","arguments":"\"Boston\"}"}}"#,
        ),
        crate::sse::named("", r#"{"event_type":"step.stop","index":5}"#),
        crate::sse::named(
            "",
            r#"{"event_type":"interaction.completed","interaction":{"id":"int_1","status":"requires_action","usage":{"total_input_tokens":11,"total_cached_tokens":5}}}"#,
        ),
    ];
    let decoded = transcoder
        .decode_reply(HttpResponse::new(sse_body(fixture)), Protocol::Interactions)
        .expect("stream decodes");
    let client = ClientContext::new(Protocol::Interactions);
    let buffered = transcoder.buffer_stream(decoded, &client).await.unwrap();
    let actual = reply_json(
        transcoder
            .encode_reply(buffered, &client)
            .unwrap()
            .into_body(),
    );
    assert_eq!(actual["status"], "requires_action");
    assert_eq!(actual["steps"][0]["signature"], "opaque");
    assert_eq!(actual["steps"][1]["id"], "fc_1");
    assert_eq!(actual["steps"][1]["arguments"], json!({"city": "Boston"}));
    assert_eq!(actual["usage"]["total_input_tokens"], 11);
    assert_eq!(actual["usage"]["total_cached_tokens"], 5);
}

#[test]
fn interactions_streamed_unknown_fields_stay_on_the_response_and_block() {
    use crate::StreamDecoder as _;

    let cx = CodecContext::default();
    let mut decoder = super::stream::Decoder::default();
    let mut events = Vec::new();
    for frame in [
        crate::sse::named(
            "",
            r#"{"event_type":"interaction.created","interaction":{"id":"int_1","model":"m","status":"in_progress","future_response":{"keep":true}}}"#,
        ),
        crate::sse::named(
            "",
            r#"{"event_type":"step.start","index":0,"step":{"type":"model_output","content":[{"type":"text","text":"hi","future_block":[]}]}}"#,
        ),
        crate::sse::named(
            "",
            r#"{"event_type":"interaction.completed","interaction":{"id":"int_1","model":"m","status":"completed","future_completion":false}}"#,
        ),
    ] {
        decoder.decode(frame, &cx, &mut events).unwrap();
    }

    let message = events.iter().find_map(|event| match event {
        StreamEvent::MessageStart { extensions, .. } => Some(extensions),
        _ => None,
    });
    assert_eq!(
        message.and_then(|extensions| {
            extensions.wire_field(Protocol::Interactions, "future_response")
        }),
        Some(&json!({"keep":true}))
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            StreamEvent::ResponseMetadata { extensions }
                if extensions.wire_field(Protocol::Interactions, "future_completion")
                    == Some(&json!(false))
        )
    }));
    let block = events.iter().find_map(|event| match event {
        StreamEvent::BlockStart {
            block: Block::Text(block),
            ..
        } => Some(block),
        _ => None,
    });
    assert_eq!(
        block.and_then(|block| {
            block
                .extensions
                .wire_field(Protocol::Interactions, "future_block")
        }),
        Some(&json!([]))
    );
}

#[tokio::test]
async fn native_streams_keep_an_unknown_completion_status() {
    let transcoder = strict_transcoder();
    let upstream = http::Response::new(json_body(
        &json!({"id":"int_1","object":"interaction","status":"unknown_status","steps":[]}),
    ));
    let decoded = transcoder
        .decode_reply(upstream, Protocol::Interactions)
        .expect("response decodes");
    let client = ClientContext::new(Endpoint::from(Protocol::Interactions).with_stream(true));
    let encoded = transcoder
        .encode_reply(decoded, &client)
        .expect("native status survives strict encoding");
    let frames = json_frames(&frames(encoded.into_body()).await);
    let completed = frames
        .iter()
        .find(|frame| frame["event_type"] == "interaction.completed")
        .expect("stream includes completion");
    assert_eq!(completed["interaction"]["status"], "unknown_status");
}

async fn decode_interaction(upstream: crate::WireResponseBody) -> mpx_model::ModelResponse {
    let transcoder = Transcoder::default();
    let decoded = transcoder
        .decode_reply(HttpResponse::new(upstream), Protocol::Interactions)
        .unwrap();
    let client = ClientContext::new(Protocol::Messages);
    let buffered = transcoder.buffer_stream(decoded, &client).await.unwrap();
    let wire = transcoder.encode_reply(buffered, &client).unwrap();
    let decoded = transcoder.decode_reply(wire, Protocol::Messages).unwrap();
    let crate::ModelResponseBody::Complete(response) = decoded.into_body() else {
        panic!("expected a complete response");
    };
    response
}

#[test]
fn interactions_preserve_response_metadata_and_count_thoughts_as_output() {
    let wire = json!({"id":"int_1","status":"completed",
        "message":{"vendor":true},
        "steps":[{"type":"model_output","content":[{"type":"text","text":"hi"}]}],
        "usage":{"total_input_tokens":11,"total_cached_tokens":5,"total_output_tokens":3,
            "total_thought_tokens":2,"total_tokens":16}});
    let decoded = Transcoder::default()
        .decode_reply(HttpResponse::new(json_body(&wire)), Protocol::Interactions)
        .expect("interaction decodes");
    let crate::ModelResponseBody::Complete(response) = decoded.into_body() else {
        panic!("expected a complete response");
    };
    assert!(response.to_message().extensions.is_empty());
    assert_eq!(response.usage.output_tokens, Some(5));
    assert_eq!(response.usage.reasoning_tokens, Some(2));
    assert_eq!(response.usage.input_tokens, Some(6));
    let encoded = Transcoder::default()
        .encode_reply(
            HttpResponse::new(crate::ModelResponseBody::Complete(response)),
            &ClientContext::new(Protocol::Interactions),
        )
        .expect("interaction encodes");
    let value = reply_json(encoded.into_body());
    assert_eq!(value["message"], wire["message"]);
    assert_eq!(value["usage"], wire["usage"]);
}

#[test]
fn interactions_accept_gemini_signatures_and_hosted_search() {
    let wire = translate(
        "/v1beta/models/gemini-3-flash-preview:generateContent",
        &json!({"contents":[
            {"role":"user","parts":[{"text":"go"}]},
            {"role":"model","parts":[{"functionCall":{"id":"a","name":"ls","args":{}},"thoughtSignature":"sig"}]},
            {"role":"user","parts":[{"functionResponse":{"id":"a","name":"ls","response":{"output":"ok"}}}]}
        ],
        "tools":[{"googleSearch":{}}]}),
        Protocol::Interactions,
    );
    assert_eq!(wire["input"][1]["signature"], "sig");
    assert_eq!(wire["tools"], json!([{"type":"google_search"}]));
}

#[test]
fn interactions_report_semantic_losses_in_shared_content_blocks() {
    let cx = CodecContext::default();
    for block in [
        Block::Json(mpx_model::JsonBlock {
            value: json!({"answer":42}),
            extensions: Extensions::new(),
        }),
        Block::refusal("I cannot help with that"),
        Block::Image(mpx_model::ImageBlock {
            source: MediaSource::Url {
                url: "https://example.test/image.png".to_owned(),
                media_type: Some("image/png".to_owned()),
            },
            detail: Some(mpx_model::ImageDetail::High.into()),
            extensions: Extensions::new(),
        }),
        Block::File(mpx_model::FileBlock {
            source: MediaSource::Url {
                url: "https://example.test/report.pdf".to_owned(),
                media_type: Some("application/pdf".to_owned()),
            },
            filename: Some("report.pdf".to_owned()),
            extensions: Extensions::new(),
        }),
    ] {
        super::content::encode_content(&block, &cx).unwrap();
    }
    super::content::encode_step(
        &Block::Reasoning(mpx_model::ReasoningBlock::redacted(None)),
        &cx,
    )
    .unwrap();

    let diagnostics = cx.diagnostics.entries();
    for (path, kind) in [
        ("content.json", DiagnosticKind::Approximated),
        ("content.refusal", DiagnosticKind::Approximated),
        ("content.image.detail", DiagnosticKind::Dropped),
        ("content.file.filename", DiagnosticKind::Dropped),
        ("step.thought.redacted", DiagnosticKind::Approximated),
    ] {
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.path == path && diagnostic.kind == kind),
            "missing {path}: {diagnostics:?}"
        );
    }
}

#[tokio::test]
async fn interactions_decode_pre_release_buffered_outputs() {
    let response = decode_interaction(json_body(&json!({"id":"int_1","status":"completed",
            "outputs":[{"type":"text","text":"hello"}]})))
    .await;
    assert_eq!(response.content, vec![Block::text("hello")]);
}

#[test]
fn unknown_events_do_not_complete_interactions() {
    use crate::StreamDecoder as _;

    let cx = CodecContext::default();
    let mut decoder = super::stream::Decoder::default();
    let mut events = Vec::new();
    for event in [
        crate::sse::named(
            "content.delta",
            r#"{"index":0,"delta":{"type":"text","text":"hi"}}"#,
        ),
        crate::sse::named(
            "message",
            r#"{"event_type":"interaction.complete","interaction":{"status":"completed"}}"#,
        ),
    ] {
        decoder.decode(event, &cx, &mut events).unwrap();
    }
    assert_eq!(events, []);
    assert!(matches!(
        decoder.finish(&cx, &mut events),
        Err(error) if error.is_interrupted()
    ));
}

#[tokio::test]
async fn interactions_buffer_stable_text_events() {
    let stream = [
        crate::sse::named(
            "",
            r#"{"event_type":"interaction.created","interaction":{"id":"int_1","status":"in_progress"}}"#,
        ),
        crate::sse::named(
            "",
            r#"{"event_type":"step.start","index":0,"step":{"type":"model_output"}}"#,
        ),
        crate::sse::named(
            "",
            r#"{"event_type":"step.delta","index":0,"delta":{"type":"text","text":"hel"}}"#,
        ),
        crate::sse::named(
            "step.delta",
            r#"{"index":0,"delta":{"type":"text","text":"lo"}}"#,
        ),
        crate::sse::named("", r#"{"event_type":"step.stop","index":0}"#),
        crate::sse::named(
            "",
            r#"{"event_type":"interaction.completed","interaction":{"id":"int_1","status":"completed"}}"#,
        ),
    ];
    let response = decode_interaction(sse_body(stream)).await;
    assert_eq!(response.content, vec![Block::text("hello")]);
}
