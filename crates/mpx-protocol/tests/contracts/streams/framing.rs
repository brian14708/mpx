use std::io;

use bytes::Bytes;
use http::{Response, header};
use http_body_util::Full;
use mpx_protocol::{ModelResponseBody, Protocol, StreamEvent, Translator};
use serde_json::json;

use super::{PROTOCOLS, STREAMS, wire_stream};
use crate::{body, transcode_sse};

async fn normalized_events(
    translator: &Translator,
    protocol: Protocol,
    chunks: Vec<Result<Bytes, io::Error>>,
) -> Vec<StreamEvent> {
    let decoded = translator
        .decode_response(wire_stream(chunks), protocol)
        .await
        .expect("fixture decodes");
    let ModelResponseBody::Stream(events) = decoded.into_body() else {
        panic!("expected streaming response");
    };
    events.into_events().await.expect("stream yields events")
}

#[tokio::test]
async fn transport_chunk_boundaries_do_not_change_protocol_events() {
    let translator = Translator::default();
    for (protocol, fixture) in PROTOCOLS.into_iter().zip(STREAMS) {
        let bytes = Bytes::from_static(fixture.as_bytes());
        let expected = normalized_events(&translator, protocol, vec![Ok(bytes.clone())]).await;
        for offset in 1..bytes.len() {
            let chunks = vec![Ok(bytes.slice(..offset)), Ok(bytes.slice(offset..))];
            let fragmented = normalized_events(&translator, protocol, chunks).await;
            assert_eq!(fragmented, expected, "{protocol} split at byte {offset}");
        }
        let single_bytes = (0..bytes.len())
            .map(|offset| Ok(bytes.slice(offset..=offset)))
            .collect();
        let fragmented = normalized_events(&translator, protocol, single_bytes).await;
        assert_eq!(fragmented, expected, "{protocol} one byte at a time");
    }
}

// Only one leading BOM is stripped; a second one prefixes the first field name.
#[tokio::test]
async fn leading_byte_order_marks_decode_the_same_at_every_chunk_boundary() {
    const BOM: &[u8] = b"\xef\xbb\xbf";
    let translator = Translator::default();
    let fixture = STREAMS[3].as_bytes();
    let plain = normalized_events(
        &translator,
        Protocol::GenerateContent,
        vec![Ok(Bytes::from_static(fixture))],
    )
    .await;
    for boms in 1..=2 {
        let bytes = Bytes::from([BOM.repeat(boms), fixture.to_vec()].concat());
        let expected = normalized_events(
            &translator,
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
                    normalized_events(&translator, Protocol::GenerateContent, chunks).await;
                assert_eq!(
                    fragmented, expected,
                    "{boms} BOMs split at {first} and {second}"
                );
            }
        }
    }
}

#[tokio::test]
async fn sse_decoding_tolerates_a_bom_after_the_stream_start() {
    let translator = Translator::default();
    let event = json!({"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}]});
    let data = format!("data: {event}\n\n");
    let bom = "\u{feff}";
    let comment = ": mpx-buffered-response-v1 generate_content e30\n";
    let cases: [(Vec<Vec<u8>>, bool); 6] = [
        (vec![format!("{bom}{data}").into()], true),
        (
            vec![
                b"\xef".to_vec(),
                [b"\xbb\xbf".as_slice(), data.as_bytes()].concat(),
            ],
            true,
        ),
        (vec![format!("{bom}{bom}{data}").into()], false),
        // A lone leading BOM chunk must not let the next chunk strip a second one.
        (vec![bom.into(), format!("{bom}{data}").into()], false),
        (vec![format!("{comment}{bom}{data}").into()], false),
        (
            vec![
                [comment.as_bytes(), b"\xef"].concat(),
                [b"\xbb\xbf".as_slice(), data.as_bytes()].concat(),
            ],
            false,
        ),
    ];
    for (chunks, decodes_text) in cases {
        let chunks = chunks
            .into_iter()
            .map(|chunk| Ok(Bytes::from(chunk)))
            .collect();
        let events = normalized_events(&translator, Protocol::GenerateContent, chunks).await;
        let has_text = events.iter().any(|event| {
            matches!(
                event,
                StreamEvent::BlockDelta {
                    delta: mpx_protocol::BlockDelta::Text(text),
                    ..
                } if text == "hi"
            )
        });
        assert_eq!(has_text, decodes_text, "{events:?}");
    }
}

// Nested vendor fields are carried in response extras; synthesized streams
// must put them back in place instead of emitting internal bookkeeping keys.

#[tokio::test]
async fn upstream_response_and_sse_event_limits_are_enforced() {
    let translator = Translator::builder()
        .max_response_bytes(64)
        .max_sse_event_bytes(256)
        .build();
    let response = Response::new(Full::new(Bytes::from(vec![b' '; 65])));
    assert!(
        translator
            .decode_response(response, Protocol::Messages)
            .await
            .unwrap_err()
            .to_string()
            .contains("64-byte limit")
    );
    let output = transcode_sse(
        &translator,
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
    let decoded = Translator::default()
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
                StreamEvent::BlockDelta { delta: mpx_protocol::BlockDelta::Text(text), .. }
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
    let translator = Translator::builder().max_response_bytes(LIMIT).build();
    let fixture = STREAMS[0].replace('\n', "\r");
    assert!(
        fixture.len() > LIMIT,
        "the probe only needs the first data line"
    );
    let padded = format!(":{}\r\r{fixture}", "x".repeat(LIMIT));

    for (payload, within_limit) in [(fixture, true), (padded, false)] {
        for chunk_size in [1, 17, LIMIT, payload.len()] {
            let chunks: Vec<_> = payload
                .as_bytes()
                .chunks(chunk_size)
                .map(Bytes::copy_from_slice)
                .collect();
            let mut upstream = wire_stream(chunks.iter().cloned().map(Ok).collect());
            upstream
                .headers_mut()
                .insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
            let mut head = Response::new(());
            head.headers_mut().clone_from(upstream.headers());
            let mut byte_decoder = translator
                .response_decoder(protocol, head.into_parts().0)
                .unwrap();
            let mut byte_events = Vec::new();
            let pushed = chunks
                .into_iter()
                .try_for_each(|chunk| byte_decoder.push(chunk, |event| byte_events.push(event)));
            let http_response = translator.decode_response(upstream, protocol).await;

            if within_limit {
                pushed.unwrap_or_else(|error| {
                    panic!("byte decoder with chunk size {chunk_size}: {error}")
                });
                let decoded = byte_decoder
                    .finish(true, |event| byte_events.push(event))
                    .unwrap();
                assert!(matches!(decoded, mpx_protocol::DecodedResponse::Stream));
                let response = http_response.unwrap_or_else(|error| {
                    panic!("HTTP decoder with chunk size {chunk_size}: {error}")
                });
                let ModelResponseBody::Stream(events) = response.into_body() else {
                    panic!("expected HTTP stream with chunk size {chunk_size}");
                };
                assert_eq!(
                    events.into_events().await.unwrap(),
                    byte_events,
                    "chunk size {chunk_size}"
                );
                assert!(
                    matches!(byte_events.last(), Some(StreamEvent::MessageStop { .. })),
                    "{byte_events:?}"
                );
            } else {
                assert!(
                    matches!(
                        pushed,
                        Err(mpx_protocol::Error::BodyTooLarge { limit: LIMIT })
                    ),
                    "chunk size {chunk_size}: {pushed:?}"
                );
                let error = http_response.unwrap_err();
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
