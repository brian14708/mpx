use crate::test_transport::HttpTranscoder as _;
use http::{Response as HttpResponse, header};
use serde_json::{Value, json};

use crate::test_support::{body, collect_body, collect_json, request, sse_json};
use crate::{
    ClientContext, CodecContext, ContentBlock, DiagnosticKind, Endpoint, Extensions, MediaSource,
    Protocol, Transcoder,
};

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
        .decode_http_request(request("/v1/interactions", &native))
        .expect("tool continuation decodes");
    let continuation = decoded.body().continuation.as_ref().expect("continuation");
    assert_eq!(continuation.previous_response_id.as_str(), "int_1");
    assert_eq!(continuation.store, Some(true));
    assert!(matches!(
        &decoded.body().messages[0].content[0],
        ContentBlock::ToolResult { call_id, .. } if call_id.as_str() == "fc_1"
    ));
    assert!(
        transcoder
            .encode_http_request(&decoded, Protocol::Responses)
            .is_err()
    );
    decoded.body_mut().stream = true;
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::Interactions)
        .expect("native continuation encodes");
    assert_eq!(encoded.wire.headers()[header::ACCEPT], "text/event-stream");
    let bytes = encoded.wire.into_body();
    let actual: Value = serde_json::from_slice(&bytes).expect("body is JSON");
    let mut expected = native;
    expected["stream"] = json!(true);
    expected["input"] = json!([{"type":"function_result","call_id":"fc_1",
        "result":[{"type":"text","text":"52°F"}]}]);
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn interactions_reasoning_and_function_argument_deltas_survive_buffering() {
    let transcoder = Transcoder::default();
    let fixture = concat!(
        r#"data: {"event_type":"interaction.created","interaction":{"id":"int_1","status":"in_progress"}}"#,
        "\n\n",
        r#"data: {"event_type":"step.start","index":2,"step":{"type":"thought"}}"#,
        "\n\n",
        r#"data: {"event_type":"step.delta","index":2,"delta":{"type":"thought_signature","signature":"opaque"}}"#,
        "\n\n",
        r#"data: {"event_type":"step.stop","index":2}"#,
        "\n\n",
        r#"data: {"event_type":"step.start","index":5,"step":{"type":"function_call","id":"fc_1","name":"weather","arguments":{}}}"#,
        "\n\n",
        r#"data: {"event_type":"step.delta","index":5,"delta":{"type":"arguments_delta","arguments":"{\"city\":"}}"#,
        "\n\n",
        r#"data: {"event_type":"step.delta","index":5,"delta":{"type":"arguments_delta","arguments":"\"Boston\"}"}}"#,
        "\n\n",
        r#"data: {"event_type":"step.stop","index":5}"#,
        "\n\n",
        r#"data: {"event_type":"interaction.completed","interaction":{"id":"int_1","status":"requires_action","usage":{"total_input_tokens":11,"total_cached_tokens":5}}}"#,
        "\n\n",
    );
    let decoded = transcoder
        .decode_response(
            HttpResponse::builder()
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(body(fixture))
                .expect("fixture response is valid"),
            Protocol::Interactions,
        )
        .await
        .expect("stream decodes");
    let buffered = transcoder
        .encode_response(decoded, &ClientContext::new(Protocol::Interactions))
        .await
        .expect("stream buffers");
    let bytes = collect_body(buffered.into_body()).await;
    let actual: Value = serde_json::from_slice(&bytes).expect("body is JSON");
    assert_eq!(actual["status"], "requires_action");
    assert_eq!(actual["steps"][0]["signature"], "opaque");
    assert_eq!(actual["steps"][1]["id"], "fc_1");
    assert_eq!(actual["steps"][1]["arguments"], json!({"city": "Boston"}));
    assert_eq!(actual["usage"]["total_input_tokens"], 11);
    assert_eq!(actual["usage"]["total_cached_tokens"], 5);
}

#[tokio::test]
async fn native_streams_keep_an_unknown_completion_status() {
    let transcoder = Transcoder::builder()
        .loss_policy(crate::LossPolicy::Reject)
        .build();
    let upstream = http::Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .body(body(
            json!({"id":"int_1","object":"interaction","status":"unknown_status","steps":[]})
                .to_string(),
        ))
        .unwrap();
    let decoded = transcoder
        .decode_response(upstream, Protocol::Interactions)
        .await
        .expect("response decodes");
    let client = ClientContext::new(Endpoint::from(Protocol::Interactions).with_stream(true));
    let encoded = transcoder
        .encode_response(decoded, &client)
        .await
        .expect("native status survives strict encoding");
    let frames = sse_json(&collect_body(encoded.into_body()).await).await;
    let completed = frames
        .iter()
        .find(|frame| frame["event_type"] == "interaction.completed")
        .expect("stream includes completion");
    assert_eq!(completed["interaction"]["status"], "unknown_status");
}

fn interactions_request_body(path: &str, client: &Value) -> Value {
    let transcoder = Transcoder::default();
    let decoded = transcoder
        .decode_http_request(request(path, client))
        .expect("client request decodes");
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::Interactions)
        .expect("request encodes for Interactions");
    serde_json::from_slice(&encoded.wire.into_body()).expect("request is JSON")
}

async fn decode_interaction(upstream: &str, stream: bool) -> crate::ModelResponse {
    let transcoder = Transcoder::default();
    let mut builder = HttpResponse::builder();
    if stream {
        builder = builder.header(header::CONTENT_TYPE, "text/event-stream");
    }
    let decoded = transcoder
        .decode_response(
            builder.body(body(upstream.to_owned())).unwrap(),
            Protocol::Interactions,
        )
        .await
        .expect("interaction decodes");
    let buffered = transcoder
        .encode_response(decoded, &ClientContext::new(Protocol::Messages))
        .await
        .expect("response buffers");
    let bytes = collect_body(buffered.into_body()).await;
    let decoded = transcoder
        .decode_response(HttpResponse::new(body(bytes)), Protocol::Messages)
        .await
        .expect("Messages response decodes");
    let crate::ModelResponseBody::Complete(response) = decoded.into_body() else {
        panic!("expected a complete response");
    };
    response
}

#[tokio::test]
async fn interactions_usage_counts_thoughts_as_output() {
    let wire = json!({"id":"int_1","status":"completed",
        "steps":[{"type":"model_output","content":[{"type":"text","text":"hi"}]}],
        "usage":{"total_input_tokens":11,"total_cached_tokens":5,"total_output_tokens":3,
            "total_thought_tokens":2,"total_tokens":16}});
    let decoded = Transcoder::default()
        .decode_response(
            HttpResponse::new(body(wire.to_string())),
            Protocol::Interactions,
        )
        .await
        .expect("interaction decodes");
    let crate::ModelResponseBody::Complete(response) = decoded.into_body() else {
        panic!("expected a complete response");
    };
    assert_eq!(response.usage.output_tokens, Some(5));
    assert_eq!(response.usage.reasoning_tokens, Some(2));
    assert_eq!(response.usage.input_tokens, Some(6));
    let encoded = Transcoder::default()
        .encode_response(
            HttpResponse::new(crate::ModelResponseBody::Complete(response)),
            &ClientContext::new(Protocol::Interactions),
        )
        .await
        .expect("interaction encodes");
    let value = collect_json(encoded.into_body()).await;
    assert_eq!(value["usage"], wire["usage"]);
}

#[test]
fn interactions_thinking_controls_send_only_allowed_values() {
    let wire = interactions_request_body(
        "/v1/responses",
        &json!({"model":"gemini-3-flash-preview","input":"hi",
            "reasoning":{"effort":"high","summary":"detailed"}}),
    );
    assert_eq!(
        wire["generation_config"],
        json!({"thinking_level":"high","thinking_summaries":"auto"})
    );
    let transcoder = Transcoder::default();
    let mut decoded = transcoder
        .decode_http_request(request(
            "/v1/responses",
            &json!({"model":"gemini-4-hydrogen","input":"hi","reasoning":{"effort":"xhigh"}}),
        ))
        .expect("request decodes");
    let mut profile = crate::capability::ModelCapabilities::for_protocol(Protocol::Interactions);
    profile.reasoning_efforts = crate::capability::ReasoningEfforts::EMPTY
        .with(crate::ReasoningEffort::Low)
        .with(crate::ReasoningEffort::Medium)
        .with(crate::ReasoningEffort::High)
        .with(crate::ReasoningEffort::XHigh);
    crate::RequestExt::context_mut(&mut decoded).set_model_capabilities(Some(profile));
    let prepared = transcoder
        .encode_http_request(&decoded, Protocol::Interactions)
        .expect("request encodes");
    let wire = crate::test_support::wire_json(&prepared);
    assert_eq!(wire["generation_config"]["thinking_level"], "xhigh");

    let wire = interactions_request_body(
        "/v1/messages",
        &json!({"model":"gemini-3-pro-preview","max_tokens":64000,
            "messages":[{"role":"user","content":"hi"}],
            "thinking":{"type":"adaptive"},"output_config":{"effort":"low"}}),
    );
    assert_eq!(wire["generation_config"]["thinking_level"], "low");
    assert!(wire["generation_config"].get("thinking_budget").is_none());

    let decoded = Transcoder::default()
        .decode_http_request(request(
            "/v1/interactions",
            &json!({"model":"m","input":"hi","generation_config":{"thinking_level":"HIGH"}}),
        ))
        .expect("request decodes");
    assert_eq!(
        decoded
            .body()
            .reasoning
            .as_ref()
            .and_then(|reasoning| reasoning.effort.as_ref())
            .map(crate::EnumToken::text),
        Some("HIGH")
    );
}

#[test]
fn interactions_accept_gemini_signatures_and_hosted_search() {
    let wire = interactions_request_body(
        "/v1beta/models/gemini-3-flash-preview:generateContent",
        &json!({"contents":[
            {"role":"user","parts":[{"text":"go"}]},
            {"role":"model","parts":[{"functionCall":{"id":"a","name":"ls","args":{}},"thoughtSignature":"sig"}]},
            {"role":"user","parts":[{"functionResponse":{"id":"a","name":"ls","response":{"output":"ok"}}}]}
        ],
        "tools":[{"googleSearch":{}}]}),
    );
    assert_eq!(wire["input"][1]["signature"], "sig");
    assert_eq!(wire["tools"], json!([{"type":"google_search"}]));
}

#[test]
fn interactions_report_semantic_losses_in_shared_content_blocks() {
    let cx = CodecContext::default();
    for block in [
        ContentBlock::Json {
            value: json!({"answer":42}),
            extensions: Extensions::new(),
        },
        ContentBlock::refusal("I cannot help with that"),
        ContentBlock::Image {
            source: MediaSource::Url {
                url: "https://example.test/image.png".to_owned(),
                media_type: Some("image/png".to_owned()),
            },
            detail: Some(crate::ImageDetail::High.into()),
            extensions: Extensions::new(),
        },
        ContentBlock::File {
            source: MediaSource::Url {
                url: "https://example.test/report.pdf".to_owned(),
                media_type: Some("application/pdf".to_owned()),
            },
            filename: Some("report.pdf".to_owned()),
            extensions: Extensions::new(),
        },
    ] {
        super::content::encode_content(&block, &cx).unwrap();
    }
    super::content::encode_step(
        &ContentBlock::Reasoning {
            text: "private reasoning".to_owned(),
            summary: Vec::new(),
            seal: None,
            redacted: true,
            extensions: Extensions::new(),
        },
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
    let response = decode_interaction(
        &json!({"id":"int_1","status":"completed",
            "outputs":[{"type":"text","text":"hello"}]})
        .to_string(),
        false,
    )
    .await;
    assert_eq!(response.content, vec![ContentBlock::text("hello")]);
}

#[test]
fn interactions_ignore_pre_release_event_names() {
    use crate::{CodecContext, StreamDecoder};

    let cx = CodecContext::default();
    for (name, payload) in [
        (
            "interaction.start",
            json!({"interaction":{"id":"int_1","status":"in_progress"}}),
        ),
        (
            "content.start",
            json!({"index":0,"content":{"type":"text","text":"hello"}}),
        ),
        (
            "content.delta",
            json!({"index":0,"delta":{"type":"text","text":"hello"}}),
        ),
        (
            "content.stop",
            json!({"index":0,"usage":{"total_input_tokens":1}}),
        ),
        (
            "interaction.complete",
            json!({"interaction":{"id":"int_1","status":"completed"}}),
        ),
    ] {
        for use_event_type in [false, true] {
            let mut payload = payload.clone();
            let event = if use_event_type {
                payload["event_type"] = json!(name);
                crate::sse::named("message", payload.to_string())
            } else {
                crate::sse::named(name, payload.to_string())
            };
            let mut decoder = super::stream::Decoder::default();
            let mut events = Vec::new();
            decoder
                .decode(event, &cx, &mut events)
                .unwrap_or_else(|error| panic!("{name} should be ignored: {error}"));
            assert!(events.is_empty(), "{name} emitted {events:?}");
            assert!(matches!(
                decoder.finish(&cx, &mut events),
                Err(crate::Error::Interrupted { .. })
            ));
        }
    }
}

#[tokio::test]
async fn interactions_buffer_stable_text_events() {
    let stream = concat!(
        r#"data: {"event_type":"interaction.created","interaction":{"id":"int_1","status":"in_progress"}}"#,
        "\n\n",
        r#"data: {"event_type":"step.start","index":0,"step":{"type":"model_output"}}"#,
        "\n\n",
        r#"data: {"event_type":"step.delta","index":0,"delta":{"type":"text","text":"hel"}}"#,
        "\n\n",
        "event: step.delta\n",
        r#"data: {"index":0,"delta":{"type":"text","text":"lo"}}"#,
        "\n\n",
        r#"data: {"event_type":"step.stop","index":0}"#,
        "\n\n",
        r#"data: {"event_type":"interaction.completed","interaction":{"id":"int_1","status":"completed"}}"#,
        "\n\n",
    );
    let response = decode_interaction(stream, true).await;
    assert_eq!(response.content, vec![ContentBlock::text("hello")]);
}
