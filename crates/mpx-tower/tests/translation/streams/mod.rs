mod framing;

use mpx_tower::transport::HttpTranscoder as _;
use std::io;

use bytes::Bytes;
use futures_util::stream;
use http::{Response, StatusCode, header};
use http_body::Frame;
use http_body_util::StreamBody;
use mpx_codec::{ClientContext, Endpoint, Transcoder};
use mpx_model::{Protocol, StreamEvent};
use rstest::rstest;
use serde_json::{Value, json};

use super::{
    body, collect_body, collect_json, request, sse_data, sse_json, strict_transcoder,
    wire_stream_fixture,
};

#[tokio::test]
async fn collecting_requires_a_successful_stop_and_keeps_the_original_outcome() {
    use mpx_codec::EventStream;
    use mpx_model::{
        ApiError, ApiErrorKind, Block, ModelResponse, ResponseAccumulator, StopReason,
    };

    let mut reply = ModelResponse::default();
    reply.push(Block::tool_call("c", "lookup", "{}"));
    reply.usage.input_tokens = Some(0);
    let mut events = reply.to_stream_events();
    let collected = EventStream::from_events(events.clone())
        .into_response()
        .await
        .unwrap();
    assert_eq!(collected, reply);

    events.pop();
    let mut interrupted = events.iter().collect::<ResponseAccumulator>();
    assert!(matches!(
        interrupted.next_segment(),
        Err(mpx_model::StreamError::Interrupted { .. })
    ));
    let partial = interrupted.into_partial();
    assert_eq!(partial.content, reply.content);
    assert!(partial.stop_reason.is(StopReason::Incomplete));
    assert!(matches!(
        EventStream::from_events(events.clone())
            .into_response()
            .await,
        Err(error) if error.is_interrupted()
    ));

    let error = ApiError::builder()
        .kind(ApiErrorKind::RateLimit)
        .message("busy")
        .status(429)
        .retry_after(std::time::Duration::from_secs(2))
        .build();
    events.push(StreamEvent::Error {
        error: Box::new(error.clone()),
    });
    let mut acc = events.iter().collect::<ResponseAccumulator>();
    assert_eq!(acc.error(), Some(&error));
    assert_eq!(acc.next_segment().unwrap_err().to_api_error(), error);
    assert_eq!(acc.finish().unwrap_err().to_api_error(), error);
    let reported = EventStream::from_events(events)
        .into_response()
        .await
        .unwrap_err();
    assert_eq!(reported.to_api_error(), error);
}

#[tokio::test]
async fn buffering_preserves_a_provider_error_even_if_the_connection_then_fails() {
    use mpx_codec::Error;
    use mpx_codec::{EventStream, ModelResponseBody};
    use mpx_model::{ApiError, ApiErrorKind};

    let error = ApiError::builder()
        .kind(ApiErrorKind::Overloaded)
        .message("busy")
        .status(503)
        .build();
    let events = EventStream::from_stream(stream::iter([
        Ok(StreamEvent::Error {
            error: Box::new(error.clone()),
        }),
        Err(Error::interrupted("connection closed")),
    ]));
    let buffered = Transcoder::default()
        .buffer_stream(
            Response::new(ModelResponseBody::Stream(events)),
            &client(Protocol::Messages, false),
        )
        .await
        .unwrap();
    assert!(matches!(buffered.into_body(), ModelResponseBody::Error(actual) if actual == error));
}

#[tokio::test]
async fn buffering_reports_each_kind_of_loss_and_strict_mode_rejects_it() {
    use mpx_codec::Error;
    use mpx_codec::{Diagnostics, EventStream, ModelResponseBody};
    use mpx_model::{
        AnnotationSource, BlockDelta, DiagnosticKind, DiagnosticStage, StopReason, TextAnnotation,
        TextSpan,
    };

    let protocol = Protocol::Responses;
    let client = client(protocol, false);
    // Without a block start, the accumulator infers the kind from the first delta.
    let response = || {
        let events = EventStream::from_events([
            StreamEvent::BlockDelta {
                index: 5,
                delta: BlockDelta::Text("ok".into()),
            },
            StreamEvent::BlockDelta {
                index: 5,
                delta: BlockDelta::Refusal("lost".into()),
            },
            StreamEvent::BlockDelta {
                index: 5,
                delta: BlockDelta::Annotation(
                    TextAnnotation::new(protocol, AnnotationSource::Document(0))
                        .with_span(TextSpan { start: 0, end: 3 }),
                ),
            },
            StreamEvent::MessageStop {
                stop_reason: StopReason::EndTurn.into(),
            },
        ]);
        Response::new(ModelResponseBody::Stream(events))
    };
    let reply = Transcoder::default()
        .buffer_stream(response(), &client)
        .await
        .unwrap();
    let diagnostics = reply.extensions().get::<Diagnostics>().unwrap().entries();
    assert_eq!(diagnostics.len(), 2);
    assert_eq!(diagnostics[0].path, "response.content[0]");
    assert_eq!(
        diagnostics[1].path,
        "response.content[0].annotations[0].span"
    );
    for diagnostic in diagnostics {
        assert_eq!(diagnostic.kind, DiagnosticKind::Dropped);
        assert_eq!(diagnostic.stage, DiagnosticStage::ClientResponseEncode);
        assert_eq!(diagnostic.protocol, protocol);
    }
    let ModelResponseBody::Complete(reply) = reply.into_body() else {
        panic!("expected a buffered reply")
    };
    let text = reply.content[0].as_text().unwrap();
    assert_eq!(text.text(), "ok");
    assert_eq!(text.annotations()[0].span, None);

    let strict = strict_transcoder();
    assert!(matches!(
        strict.buffer_stream(response(), &client).await,
        Err(Error::LossPolicy { message }) if message.contains("response.content[0]")
    ));
}

fn wire_stream(
    chunks: Vec<Result<Bytes, io::Error>>,
) -> Response<impl http_body::Body<Data = Bytes, Error = io::Error>> {
    let frames = stream::iter(chunks.into_iter().map(|chunk| chunk.map(Frame::data)));
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(StreamBody::new(frames))
        .expect("fixture response is valid")
}

fn client(protocol: Protocol, stream: bool) -> ClientContext {
    ClientContext::new(Endpoint::from(protocol).with_stream(stream)).with_include_usage(true)
}

fn wire_text_and_usage(protocol: Protocol, wire: &Value) -> (&Value, u64, u64) {
    let (text, input, output) = match protocol {
        Protocol::ChatCompletions => (
            &wire["choices"][0]["message"]["content"],
            &wire["usage"]["prompt_tokens"],
            &wire["usage"]["completion_tokens"],
        ),
        Protocol::Responses => (
            &wire["output"][0]["content"][0]["text"],
            &wire["usage"]["input_tokens"],
            &wire["usage"]["output_tokens"],
        ),
        Protocol::Messages => (
            &wire["content"][0]["text"],
            &wire["usage"]["input_tokens"],
            &wire["usage"]["output_tokens"],
        ),
        Protocol::GenerateContent => (
            &wire["candidates"][0]["content"]["parts"][0]["text"],
            &wire["usageMetadata"]["promptTokenCount"],
            &wire["usageMetadata"]["candidatesTokenCount"],
        ),
        Protocol::Interactions => (
            &wire["steps"][0]["content"][0]["text"],
            &wire["usage"]["total_input_tokens"],
            &wire["usage"]["total_output_tokens"],
        ),
    };
    (
        text,
        input.as_u64().expect("input token count"),
        output.as_u64().expect("output token count"),
    )
}

#[rstest]
#[tokio::test]
async fn text_and_usage_survive_each_protocol_pair_for_streaming_and_buffered_clients(
    #[values(
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    origin: Protocol,
    #[values(
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    target: Protocol,
    #[values(false, true)] streaming: bool,
) {
    let transcoder = Transcoder::default();
    let fixture = wire_stream_fixture(origin);
    let decoded = transcoder
        .decode_response(
            wire_stream(vec![Ok(Bytes::from_static(fixture.as_bytes()))]),
            origin,
        )
        .await
        .expect("wire response decodes");
    let translated = transcoder
        .encode_response(decoded, &client(target, streaming))
        .await
        .unwrap_or_else(|error| panic!("{origin} to {target}: {error}"));
    assert_eq!(translated.status(), StatusCode::OK);
    let bytes = collect_body(translated.into_body()).await;
    if streaming {
        assert_successful_stream(target, &sse_data(&bytes).await);
    } else {
        let wire: Value = serde_json::from_slice(&bytes).expect("buffered result is JSON");
        assert_eq!(
            wire_text_and_usage(target, &wire),
            (&json!("Hi 🦉"), 11, 3),
            "{origin} to {target}"
        );
    }
}

fn assert_successful_stream(target: Protocol, messages: &[String]) {
    let mut text = String::new();
    let mut terminal = 0;
    let mut usage = None;
    for message in messages {
        if message == "[DONE]" {
            assert!(matches!(
                target,
                Protocol::ChatCompletions | Protocol::Interactions
            ));
            continue;
        }
        let value: Value = serde_json::from_str(message).expect("stream data is JSON");
        let (delta, ended, tokens) = match target {
            Protocol::ChatCompletions => (
                value.pointer("/choices/0/delta/content"),
                value
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    == Some("stop"),
                value["usage"]["prompt_tokens"]
                    .as_u64()
                    .zip(value["usage"]["completion_tokens"].as_u64()),
            ),
            Protocol::Responses => (
                (value["type"] == "response.output_text.delta").then_some(&value["delta"]),
                value["type"] == "response.completed",
                value["response"]["usage"]["input_tokens"]
                    .as_u64()
                    .zip(value["response"]["usage"]["output_tokens"].as_u64()),
            ),
            Protocol::Messages => (
                value.pointer("/delta/text"),
                value["type"] == "message_stop",
                value["usage"]["input_tokens"]
                    .as_u64()
                    .zip(value["usage"]["output_tokens"].as_u64()),
            ),
            Protocol::GenerateContent => (
                value.pointer("/candidates/0/content/parts/0/text"),
                value
                    .pointer("/candidates/0/finishReason")
                    .and_then(Value::as_str)
                    == Some("STOP"),
                value["usageMetadata"]["promptTokenCount"]
                    .as_u64()
                    .zip(value["usageMetadata"]["candidatesTokenCount"].as_u64()),
            ),
            Protocol::Interactions => (
                value.pointer("/delta/text"),
                value["event_type"] == "interaction.completed",
                value["interaction"]["usage"]["total_input_tokens"]
                    .as_u64()
                    .zip(value["interaction"]["usage"]["total_output_tokens"].as_u64()),
            ),
        };
        if let Some(delta) = delta.and_then(Value::as_str) {
            text.push_str(delta);
        }
        if target == Protocol::ChatCompletions && tokens.is_some() {
            assert_eq!(terminal, 1, "Chat usage follows the terminal choice");
            assert_eq!(value["choices"], json!([]));
            assert!(usage.is_none(), "Chat emits one usage chunk");
        }
        terminal += usize::from(ended);
        usage = tokens.or(usage);
    }
    assert_eq!(text, "Hi 🦉", "{target}");
    assert_eq!(terminal, 1, "{target}");
    assert_eq!(usage, Some((11, 3)), "{target}");
    if target == Protocol::ChatCompletions {
        assert_eq!(messages.last().map(String::as_str), Some("[DONE]"));
    }
}

#[rstest]
#[tokio::test]
async fn interrupted_streams_fail_in_each_upstream_protocol(
    #[values(
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    protocol: Protocol,
    #[values("early EOF", "transport failure", "malformed event")] failure: &str,
    #[values(false, true)] streaming: bool,
) {
    let transcoder = Transcoder::default();
    let fixture = wire_stream_fixture(protocol);
    let frames: Vec<_> = fixture.trim_end().split("\n\n").collect();
    let terminal_frames = match protocol {
        Protocol::ChatCompletions | Protocol::Messages | Protocol::Interactions => 2,
        Protocol::Responses | Protocol::GenerateContent => 1,
    };
    let prefix = frames[..frames.len() - terminal_frames].join("\n\n") + "\n\n";
    let mut chunks = vec![Ok(Bytes::from(prefix))];
    match failure {
        "transport failure" => chunks.push(Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "upstream connection cut",
        ))),
        "malformed event" => chunks.push(Ok(Bytes::from_static(b"data: {\n\n"))),
        _ => {}
    }
    let decoded = transcoder
        .decode_response(wire_stream(chunks), protocol)
        .await
        .expect("prefix decodes");
    let translated = transcoder
        .encode_response(decoded, &client(Protocol::Responses, streaming))
        .await
        .unwrap_or_else(|error| panic!("{protocol} {failure}: {error}"));
    let status = translated.status();
    let bytes = collect_body(translated.into_body()).await;
    if streaming {
        assert_eq!(status, StatusCode::OK);
        let events: Vec<Value> = sse_data(&bytes)
            .await
            .into_iter()
            .map(|data| serde_json::from_str(&data).expect("stream data is JSON"))
            .collect();
        assert!(
            events
                .iter()
                .any(|event| event["type"] == "response.output_text.delta"),
            "{protocol}"
        );
        assert_eq!(
            events.last().expect("terminal event")["type"],
            "response.failed",
            "{protocol}"
        );
        assert!(
            !events
                .iter()
                .any(|event| event["type"] == "response.completed"),
            "{protocol}"
        );
    } else {
        assert_eq!(status, StatusCode::BAD_GATEWAY, "{protocol}");
        let error: Value = serde_json::from_slice(&bytes).expect("buffered error is JSON");
        assert!(error["error"]["message"].is_string(), "{protocol}");
    }
}

#[tokio::test]
async fn content_events_are_held_until_inspected_and_replayed() {
    use mpx_codec::EventStream;
    use mpx_model::{Block, BlockDelta, StopReason, Usage};
    let start = StreamEvent::MessageStart {
        id: "m".into(),
        model: "m".to_owned(),
        protocol: None,
        extensions: mpx_model::Extensions::new(),
    };
    assert!(!start.is_content());
    assert!(!StreamEvent::Ping.is_content());
    assert!(
        !StreamEvent::Usage {
            usage: Usage::default()
        }
        .is_content()
    );
    let empty = StreamEvent::BlockDelta {
        index: 0,
        delta: BlockDelta::Text(String::new()),
    };
    assert!(!empty.is_content());
    let text = StreamEvent::BlockDelta {
        index: 0,
        delta: BlockDelta::Reasoning("r".to_owned()),
    };
    assert!(text.is_content());
    let block = StreamEvent::BlockStart {
        index: 0,
        block: Block::text(""),
    };
    assert!(block.is_content());

    let events = vec![
        start,
        StreamEvent::Ping,
        empty,
        text,
        StreamEvent::MessageStop {
            stop_reason: StopReason::EndTurn.into(),
        },
    ];
    let mut stream = EventStream::from_events(events.clone());
    let held = stream.inspect_until_content(<[_]>::len).await;
    assert_eq!(held, 4);
    assert_eq!(stream.into_events().await.unwrap(), events);
}

#[rstest]
#[tokio::test]
async fn stream_edits_are_reencoded_for_both_client_formats(
    #[values(false, true)] streaming: bool,
) {
    use mpx_tower::transport::HttpReply as _;

    let transcoder = Transcoder::default();
    let fixture = wire_stream_fixture(Protocol::ChatCompletions);
    let upstream = wire_stream(vec![Ok(Bytes::from_static(fixture.as_bytes()))]);
    let request = transcoder
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({
                "model":"m","messages":[{"role":"user","content":"hi"}],"stream":streaming
            }),
        ))
        .unwrap();
    let prepared = transcoder
        .encode_http_request(&request, Protocol::ChatCompletions)
        .unwrap();
    let mut response = prepared.reply.decode(upstream).await.unwrap();
    let mpx_tower::ResponseBody::Model(mpx_codec::ModelResponseBody::Stream(events)) =
        response.body_mut()
    else {
        panic!("expected SSE events");
    };
    *events = std::mem::take(events).map(|mut event| {
        if let StreamEvent::BlockDelta {
            delta: mpx_model::BlockDelta::Text(text),
            ..
        } = &mut event
        {
            text.make_ascii_uppercase();
        }
        event
    });
    let response = prepared.reply.encode(response).await.unwrap();
    if streaming {
        let frames = sse_json(&collect_body(response.into_body()).await).await;
        assert!(
            frames
                .iter()
                .any(|frame| frame["choices"][0]["delta"]["content"] == "HI ")
        );
    } else {
        let wire = collect_json(response.into_body()).await;
        assert_eq!(wire["choices"][0]["message"]["content"], "HI 🦉");
    }
}

#[rstest]
#[case::chat(
    Protocol::ChatCompletions,
    r#"{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hi","vendor_msg":1},"finish_reason":"stop","vendor_choice":2}]}"#
)]
#[case::gemini(
    Protocol::GenerateContent,
    r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP","vendor_candidate":3}],"promptFeedback":{"vendor_feedback":4}}"#
)]
#[tokio::test]
async fn synthesized_streams_never_emit_internal_extra_keys(
    #[case] protocol: Protocol,
    #[case] payload: &str,
) {
    let transcoder = Transcoder::default();
    let wire = Response::new(body(payload.to_owned()));
    let decoded = transcoder
        .decode_response(wire, protocol)
        .await
        .expect("complete response decodes");
    let encoded = transcoder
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

#[tokio::test]
async fn interactions_calls_finish_as_tool_calls_in_json_and_streams() {
    let step = json!({"type":"function_call","id":"f1","name":"lookup","arguments":{"v":21}});
    let text = json!({"type":"model_output","content":[{"type":"text","text":"checking"}]});
    let reply = json!({"id":"i","model":"m","status":"completed","steps":[text,step]});
    let completed = json!({"event_type":"interaction.completed","interaction":reply});
    let full = super::transcode_response(
        &strict_transcoder(),
        Protocol::Interactions,
        Protocol::ChatCompletions,
        "application/json",
        reply.to_string(),
        false,
    )
    .await;
    let full: Value = serde_json::from_slice(&full).unwrap();
    assert_eq!(full["choices"][0]["finish_reason"], "tool_calls");
    for frames in [
        vec![completed.clone()],
        vec![
            json!({"event_type":"interaction.created","interaction":{"id":"i","model":"m","status":"in_progress"}}),
            json!({"event_type":"step.start","index":0,"step":text}),
            json!({"event_type":"step.stop","index":0}),
            completed.clone(),
        ],
        vec![
            json!({"event_type":"interaction.created","interaction":{"id":"i","model":"m","status":"in_progress"}}),
            json!({"event_type":"step.start","index":0,"step":text}),
            json!({"event_type":"step.stop","index":0}),
            json!({"event_type":"step.start","index":1,"step":step}),
            json!({"event_type":"step.stop","index":1}),
            completed,
        ],
    ] {
        let data = super::transcode_sse(
            &strict_transcoder(),
            Protocol::Interactions,
            Protocol::ChatCompletions,
            super::sse_frames(&frames),
            false,
        )
        .await;
        let buffered: Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(buffered["choices"], full["choices"]);
    }
}
