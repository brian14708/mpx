use mpx_tower::transport::HttpTranscoder as _;
use std::io;

use bytes::Bytes;
use http::{Response, header};
use http_body_util::Full;
use mpx_codec::{ModelResponseBody, Transcoder};
use mpx_model::{Protocol, StreamEvent};
use rstest::rstest;
use serde_json::json;

use super::wire_stream;
use crate::{body, transcode_sse, wire_stream_fixture};

async fn normalized_events(
    transcoder: &Transcoder,
    protocol: Protocol,
    chunks: Vec<Result<Bytes, io::Error>>,
) -> Vec<StreamEvent> {
    let decoded = transcoder
        .decode_response(wire_stream(chunks), protocol)
        .await
        .expect("fixture decodes");
    let ModelResponseBody::Stream(events) = decoded.into_body() else {
        panic!("expected streaming response");
    };
    events.into_events().await.expect("stream yields events")
}

#[rstest]
#[tokio::test]
async fn transport_chunk_boundaries_do_not_change_protocol_events(
    #[values(
        Protocol::ChatCompletions,
        Protocol::Responses,
        Protocol::Messages,
        Protocol::GenerateContent,
        Protocol::Interactions
    )]
    protocol: Protocol,
) {
    let transcoder = Transcoder::default();
    let bytes = Bytes::from_static(wire_stream_fixture(protocol).as_bytes());
    let expected = normalized_events(&transcoder, protocol, vec![Ok(bytes.clone())]).await;
    for offset in 1..bytes.len() {
        let chunks = vec![Ok(bytes.slice(..offset)), Ok(bytes.slice(offset..))];
        let fragmented = normalized_events(&transcoder, protocol, chunks).await;
        assert_eq!(fragmented, expected, "{protocol} split at byte {offset}");
    }
    let single_bytes = (0..bytes.len())
        .map(|offset| Ok(bytes.slice(offset..=offset)))
        .collect();
    let fragmented = normalized_events(&transcoder, protocol, single_bytes).await;
    assert_eq!(fragmented, expected, "{protocol} one byte at a time");
}

// Only one leading BOM is stripped; a second one prefixes the first field name.
#[rstest]
#[tokio::test]
async fn leading_byte_order_marks_decode_the_same_at_every_chunk_boundary(
    #[values(1, 2)] boms: usize,
) {
    const BOM: &[u8] = b"\xef\xbb\xbf";
    let transcoder = Transcoder::default();
    let fixture = wire_stream_fixture(Protocol::GenerateContent).as_bytes();
    let plain = normalized_events(
        &transcoder,
        Protocol::GenerateContent,
        vec![Ok(Bytes::from_static(fixture))],
    )
    .await;
    let bytes = Bytes::from([BOM.repeat(boms), fixture.to_vec()].concat());
    let expected = normalized_events(
        &transcoder,
        Protocol::GenerateContent,
        vec![Ok(bytes.clone())],
    )
    .await;
    if boms == 1 {
        assert_eq!(expected, plain);
    } else {
        assert_ne!(expected, plain, "a second BOM must not be stripped");
    }
    for first in 0..=BOM.len() * boms {
        for second in first..=BOM.len() * boms + 1 {
            let chunks = vec![
                Ok(bytes.slice(..first)),
                Ok(bytes.slice(first..second)),
                Ok(bytes.slice(second..)),
            ];
            let fragmented =
                normalized_events(&transcoder, Protocol::GenerateContent, chunks).await;
            assert_eq!(
                fragmented, expected,
                "{boms} BOMs split at {first} and {second}"
            );
        }
    }
}

#[tokio::test]
async fn sse_decoding_tolerates_a_bom_after_the_stream_start() {
    let transcoder = Transcoder::default();
    let event = json!({"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}]});
    let data = format!("data: {event}\n\n");
    let bom = "\u{feff}";
    let comment = ": ignored comment\n";
    let cases: [Vec<Vec<u8>>; 2] = [
        vec![format!("{comment}{bom}{data}").into()],
        vec![
            [comment.as_bytes(), b"\xef"].concat(),
            [b"\xbb\xbf".as_slice(), data.as_bytes()].concat(),
        ],
    ];
    for chunks in cases {
        let chunks = chunks
            .into_iter()
            .map(|chunk| Ok(Bytes::from(chunk)))
            .collect();
        let events = normalized_events(&transcoder, Protocol::GenerateContent, chunks).await;
        let has_text = events.iter().any(|event| {
            matches!(
                event,
                StreamEvent::BlockDelta {
                    delta: mpx_model::BlockDelta::Text(text),
                    ..
                } if text == "hi"
            )
        });
        assert!(!has_text, "{events:?}");
    }
}

#[tokio::test]
async fn upstream_response_and_sse_event_limits_are_enforced() {
    let transcoder = Transcoder::builder()
        .max_response_bytes(64)
        .max_sse_event_bytes(256)
        .build();
    let response = Response::new(Full::new(Bytes::from(vec![b' '; 65])));
    assert!(
        transcoder
            .decode_response(response, Protocol::Messages)
            .await
            .unwrap_err()
            .to_string()
            .contains("64-byte limit")
    );
    let output = transcode_sse(
        &transcoder,
        Protocol::ChatCompletions,
        Protocol::Responses,
        format!("data: {}\n\n", " ".repeat(256)),
        true,
    )
    .await;
    assert!(
        std::str::from_utf8(&output)
            .unwrap()
            .contains("256-byte limit")
    );
}

async fn stream_events(protocol: Protocol, content_type: &str, payload: &str) -> Vec<StreamEvent> {
    let upstream = Response::builder()
        .header(header::CONTENT_TYPE, content_type)
        .body(body(payload.to_owned()))
        .unwrap();
    let decoded = Transcoder::default()
        .decode_response(upstream, protocol)
        .await
        .unwrap();
    match decoded.into_body() {
        ModelResponseBody::Stream(events) => events.into_events().await.unwrap(),
        ModelResponseBody::Complete(response) => response.to_stream_events(),
        other => panic!("unexpected body {other:?}"),
    }
}

fn error_message(events: &[StreamEvent]) -> Option<String> {
    events.iter().find_map(|event| match event {
        StreamEvent::Error { error } => Some(error.message.clone()),
        _ => None,
    })
}

#[tokio::test]
async fn bare_json_errors_in_event_streams_reach_the_client() {
    let chunk = json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"hi"}}]});
    let payload = format!(
        "data: {chunk}\n\n{{\"error\":{{\"message\":\"upstream exploded\",\"type\":\"server_error\"}}}}\n"
    );
    let events = stream_events(Protocol::ChatCompletions, "text/event-stream", &payload).await;
    assert_eq!(error_message(&events).as_deref(), Some("upstream exploded"));

    let payload = r#"[{"error":{"code":503,"message":"model overloaded","status":"UNAVAILABLE"}}]"#;
    let events = stream_events(Protocol::GenerateContent, "text/event-stream", payload).await;
    assert_eq!(error_message(&events).as_deref(), Some("model overloaded"));

    // Other bare JSON is ignored, as SSE ignores any non-field line.
    let payload = format!("{{\"note\":1}}\ndata: {chunk}\n\ndata: [DONE]\n\n");
    let events = stream_events(Protocol::ChatCompletions, "text/event-stream", &payload).await;
    assert!(error_message(&events).is_none(), "{events:?}");
}

#[tokio::test]
async fn mislabeled_event_streams_are_sniffed() {
    let chunk = json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"sniffed"},"finish_reason":"stop"}]});
    let payload = format!("data: {chunk}\n\ndata: [DONE]\n\n");
    for content_type in ["application/json", "text/plain"] {
        let events = stream_events(Protocol::ChatCompletions, content_type, &payload).await;
        assert!(
            events.iter().any(|event| matches!(
                event,
                StreamEvent::BlockDelta { delta: mpx_model::BlockDelta::Text(text), .. }
                    if text == "sniffed"
            )),
            "{content_type}: {events:?}"
        );
    }
    // A JSON reply to a streaming request still decodes as a complete response.
    let events = stream_events(
        Protocol::ChatCompletions,
        "application/json",
        r#"{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
    )
    .await;
    assert!(matches!(
        events.last(),
        Some(StreamEvent::MessageStop { .. })
    ));
}

#[tokio::test]
async fn mislabeled_sse_probe_limit_is_independent_of_transport_and_chunk_size() {
    const LIMIT: usize = 350;
    let protocol = Protocol::ChatCompletions;
    let transcoder = Transcoder::builder().max_response_bytes(LIMIT).build();
    let fixture = wire_stream_fixture(protocol).replace('\n', "\r");
    assert!(
        fixture.len() > LIMIT,
        "the probe only needs the first data line"
    );
    let padded = format!(":{}\r\r{fixture}", "x".repeat(LIMIT));

    let mut parsed = Vec::new();
    let mut decoder = transcoder.response_stream_decoder(protocol);
    let mut framer = mpx_tower::transport::SseFramer::new(1024);
    framer
        .push(Bytes::copy_from_slice(fixture.as_bytes()), |frame| {
            decoder
                .push(frame, |event| parsed.push(event))
                .map(mpx_codec::StreamStatus::is_terminal)
        })
        .unwrap();
    framer
        .finish(|frame| {
            decoder
                .push(frame, |event| parsed.push(event))
                .map(mpx_codec::StreamStatus::is_terminal)
        })
        .unwrap();
    decoder.finish(|event| parsed.push(event)).unwrap();
    assert!(matches!(
        parsed.last(),
        Some(StreamEvent::MessageStop { .. })
    ));

    for (payload, within_limit) in [(fixture, true), (padded, false)] {
        for chunk_size in [1, 17, LIMIT, payload.len()] {
            let chunks = payload
                .as_bytes()
                .chunks(chunk_size)
                .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
                .collect();
            let mut upstream = wire_stream(chunks);
            upstream
                .headers_mut()
                .insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
            let response = transcoder.decode_response(upstream, protocol).await;
            if within_limit {
                let ModelResponseBody::Stream(events) = response.unwrap().into_body() else {
                    panic!("expected HTTP stream with chunk size {chunk_size}");
                };
                assert_eq!(
                    events.into_events().await.unwrap(),
                    parsed,
                    "chunk size {chunk_size}"
                );
            } else {
                let error = response.unwrap_err();
                assert!(
                    error.to_string().contains(&format!("{LIMIT}-byte limit")),
                    "chunk size {chunk_size}: {error}"
                );
            }
        }
    }
}

#[tokio::test]
async fn large_sse_events_are_accepted() {
    let text = "y".repeat(2 * 1024 * 1024);
    let chunk = json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":text},"finish_reason":"stop"}]});
    let payload = format!("data: {chunk}\n\ndata: [DONE]\n\n");
    let events = stream_events(Protocol::ChatCompletions, "text/event-stream", &payload).await;
    assert!(error_message(&events).is_none());
}
