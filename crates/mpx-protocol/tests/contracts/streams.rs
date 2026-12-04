use std::io;

use bytes::Bytes;
use futures_util::stream;
use http::{Response, StatusCode, header};
use http_body::Frame;
use http_body_util::{Full, StreamBody};
use mpx_protocol::{
    ApiErrorKind, ClientContext, Diagnostics, Endpoint, LossPolicy, ModelResponseBody, Protocol,
    StreamEvent, Translator, prelude::*,
};
use serde_json::{Value, json};

use super::{body, collect_body, sse_data, sse_frames, sse_json, transcode_sse};

const PROTOCOLS: [Protocol; 5] = [
    Protocol::ChatCompletions,
    Protocol::Responses,
    Protocol::Messages,
    Protocol::GenerateContent,
    Protocol::Interactions,
];

const STREAMS: [&str; 5] = [
    concat!(
        include_str!("../../src/openai_chat/fixtures/stream.sse"),
        "\n"
    ),
    concat!(
        include_str!("../../src/openai_responses/fixtures/stream.sse"),
        "\n"
    ),
    concat!(
        include_str!("../../src/anthropic_messages/fixtures/stream.sse"),
        "\n"
    ),
    concat!(include_str!("../../src/gemini/fixtures/stream.sse"), "\n"),
    concat!(
        include_str!("../../src/interactions/fixtures/stream.sse"),
        "\n"
    ),
];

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
        _ => unreachable!("matrix enumerates the built-in adapters"),
    };
    (
        text,
        input.as_u64().expect("input token count"),
        output.as_u64().expect("output token count"),
    )
}

#[tokio::test]
async fn text_and_usage_survive_each_protocol_pair_for_streaming_and_buffered_clients() {
    let translator = Translator::default();
    for (origin, fixture) in PROTOCOLS.into_iter().zip(STREAMS) {
        for target in PROTOCOLS {
            for streaming in [false, true] {
                let decoded = translator
                    .decode_response(
                        wire_stream(vec![Ok(Bytes::from_static(fixture.as_bytes()))]),
                        origin,
                    )
                    .await
                    .expect("wire response decodes");
                let translated = translator
                    .encode_response(decoded, &client(target, streaming))
                    .await
                    .unwrap_or_else(|error| panic!("{origin} to {target}: {error}"));
                assert_eq!(translated.status(), StatusCode::OK);
                let bytes = collect_body(translated.into_body()).await;
                if streaming {
                    assert_successful_stream(target, &sse_data(&bytes).await);
                } else {
                    let wire: Value =
                        serde_json::from_slice(&bytes).expect("buffered result is JSON");
                    assert_eq!(
                        wire_text_and_usage(target, &wire),
                        (&json!("Hi 🦉"), 11, 3),
                        "{origin} to {target}"
                    );
                }
            }
        }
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
            _ => unreachable!("matrix enumerates the built-in adapters"),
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
async fn interrupted_streams_fail_in_each_upstream_protocol() {
    let translator = Translator::default();
    for (protocol, fixture) in PROTOCOLS.into_iter().zip(STREAMS) {
        for failure in ["early EOF", "transport failure", "malformed event"] {
            let frames: Vec<_> = fixture.trim_end().split("\n\n").collect();
            let terminal_frames = match protocol {
                Protocol::ChatCompletions | Protocol::Messages | Protocol::Interactions => 2,
                Protocol::Responses | Protocol::GenerateContent => 1,
                _ => unreachable!("matrix enumerates the built-in adapters"),
            };
            let prefix = frames[..frames.len() - terminal_frames].join("\n\n") + "\n\n";
            for streaming in [false, true] {
                let mut chunks = vec![Ok(Bytes::from(prefix.clone()))];
                match failure {
                    "transport failure" => chunks.push(Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "upstream connection cut",
                    ))),
                    "malformed event" => chunks.push(Ok(Bytes::from_static(b"data: {\n\n"))),
                    _ => {}
                }
                let decoded = translator
                    .decode_response(wire_stream(chunks), protocol)
                    .await
                    .expect("prefix decodes");
                let translated = translator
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
                    let error: Value =
                        serde_json::from_slice(&bytes).expect("buffered error is JSON");
                    assert!(error["error"]["message"].is_string(), "{protocol}");
                }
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
        let mut decoded = translator
            .decode_response(wire, protocol)
            .await
            .expect("complete response decodes");
        decoded.disable_replay();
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
        let request = super::request(
            "/v1/messages",
            &json!({
                "model":"m","messages":[{"role":"user","content":"hello"}],"stream":streaming
            }),
        );
        let upstream = wire_stream(vec![Ok(Bytes::copy_from_slice(frames.as_bytes()))]);
        let prepared = translator
            .translate_request(request, Protocol::ChatCompletions)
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
async fn large_sse_events_are_accepted() {
    let text = "y".repeat(2 * 1024 * 1024);
    let chunk = json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":text},"finish_reason":"stop"}]});
    let payload = format!("data: {chunk}\n\ndata: [DONE]\n\n");
    let events = stream_events(Protocol::ChatCompletions, "text/event-stream", &payload).await;
    assert!(error_message(&events).is_none());
}

#[tokio::test]
async fn content_events_are_held_until_inspected_and_replayed() {
    use mpx_protocol::{BlockDelta, ContentBlock, EventStream, StopReason, Usage};
    let start = StreamEvent::MessageStart {
        id: "m".to_owned(),
        model: "m".to_owned(),
        extra: None,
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
            stop_reason: StopReason::EndTurn,
        },
    ];
    let mut stream = EventStream::from_events(events.clone());
    let held = stream.inspect_until_content(<[_]>::len).await;
    assert_eq!(held, 4);
    assert_eq!(stream.into_events().await.unwrap(), events);
}
