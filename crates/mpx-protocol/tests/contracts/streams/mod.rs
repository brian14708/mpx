mod framing;

use mpx_tower::transport::HttpTranscoder as _;
use std::io;

use bytes::Bytes;
use futures_util::stream;
use http::{Response, StatusCode, header};
use http_body::Frame;
use http_body_util::StreamBody;
use mpx_protocol::{ClientContext, Endpoint, Protocol, StreamEvent, Transcoder};
use rstest::rstest;
use serde_json::{Value, json};

use super::{body, collect_body, collect_json, request, sse_data, sse_json};

const STREAMS: [&str; 5] = [
    concat!(
        include_str!("../../../src/openai_chat/fixtures/stream.sse"),
        "\n"
    ),
    concat!(
        include_str!("../../../src/openai_responses/fixtures/stream.sse"),
        "\n"
    ),
    concat!(
        include_str!("../../../src/anthropic_messages/fixtures/stream.sse"),
        "\n"
    ),
    concat!(
        include_str!("../../../src/gemini/fixtures/stream.sse"),
        "\n"
    ),
    concat!(
        include_str!("../../../src/interactions/fixtures/stream.sse"),
        "\n"
    ),
];

fn stream_fixture(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::ChatCompletions => STREAMS[0],
        Protocol::Responses => STREAMS[1],
        Protocol::Messages => STREAMS[2],
        Protocol::GenerateContent => STREAMS[3],
        Protocol::Interactions => STREAMS[4],
        _ => unreachable!("matrix enumerates the built-in codecs"),
    }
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
        _ => unreachable!("matrix enumerates the built-in codecs"),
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
    let fixture = stream_fixture(origin);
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
            _ => unreachable!("matrix enumerates the built-in codecs"),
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
    let fixture = stream_fixture(protocol);
    let frames: Vec<_> = fixture.trim_end().split("\n\n").collect();
    let terminal_frames = match protocol {
        Protocol::ChatCompletions | Protocol::Messages | Protocol::Interactions => 2,
        Protocol::Responses | Protocol::GenerateContent => 1,
        _ => unreachable!("matrix enumerates the built-in codecs"),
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
    use mpx_protocol::{BlockDelta, ContentBlock, EventStream, StopReason, Usage};
    let start = StreamEvent::MessageStart {
        id: "m".to_owned(),
        model: "m".to_owned(),
        protocol: None,
        extensions: mpx_protocol::Extensions::new(),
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
        block: ContentBlock::text(""),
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
    let complete = Bytes::from_static(br#"{"id":"c","model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"before"}}]}"#);
    let endpoint = Endpoint::from(Protocol::ChatCompletions).with_stream(true);
    let stream_client = ClientContext::new(endpoint);
    let normalized = transcoder
        .decode_response(
            Response::new(http_body_util::Full::new(complete)),
            Protocol::ChatCompletions,
        )
        .await
        .unwrap();
    let outgoing = transcoder
        .encode_response(normalized, &stream_client)
        .await
        .unwrap();
    let stream = collect_body(outgoing.into_body()).await;
    let upstream = Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(http_body_util::Full::new(stream))
        .unwrap();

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
    let mpx_tower::ResponseBody::Model(mpx_protocol::ModelResponseBody::Stream(events)) =
        response.body_mut()
    else {
        panic!("expected SSE events");
    };
    *events = std::mem::take(events).map(|mut event| {
        if let StreamEvent::BlockDelta {
            delta: mpx_protocol::BlockDelta::Text(text),
            ..
        } = &mut event
        {
            *text = "edited".into();
        }
        event
    });
    let response = prepared.reply.encode(response).await.unwrap();
    if streaming {
        let frames = sse_json(&collect_body(response.into_body()).await).await;
        assert!(
            frames
                .iter()
                .any(|frame| frame["choices"][0]["delta"]["content"] == "edited")
        );
    } else {
        let wire = collect_json(response.into_body()).await;
        assert_eq!(wire["choices"][0]["message"]["content"], "edited");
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
