//! Transcoder throughput: request encode, whole replies, and streamed replies.
//!
//! Covers same-protocol and cross-protocol routes so same-protocol normalization
//! and cross-protocol per-token encoding costs show up separately.

use mpx_tower::transport::{HttpReply as _, HttpTranscoder as _, PreparedHttpRequest};
use std::fmt::Write as _;

use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use http_body_util::{BodyExt, Full};
use mpx_codec::{RequestExt as _, Transcoder};
use mpx_model::Protocol;
use serde_json::json;

const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

fn chat_request(stream: bool, history: usize, image_bytes: usize) -> Bytes {
    let mut messages = vec![json!({"role": "system", "content": "You are terse."})];
    for turn in 0..history {
        messages.push(json!({"role": "user", "content": format!("question {turn} ").repeat(40)}));
        messages.push(json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": format!("call_{turn}"),
                "type": "function",
                "function": {"name": "lookup", "arguments": format!("{{\"q\":\"{turn}\"}}")},
            }],
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("call_{turn}"),
            "content": format!("result {turn} ").repeat(60),
        }));
    }
    let mut last = vec![json!({"type": "text", "text": "Describe it."})];
    if image_bytes > 0 {
        let data = PNG_1X1.repeat(image_bytes / PNG_1X1.len() + 1);
        last.push(json!({
            "type": "image_url",
            "image_url": {"url": format!("data:image/png;base64,{data}")},
        }));
    }
    messages.push(json!({"role": "user", "content": last}));
    Bytes::from(
        json!({
            "model": "model",
            "max_completion_tokens": 1024,
            "stream": stream,
            "messages": messages,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Looks things up.",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                },
            }],
        })
        .to_string(),
    )
}

fn decoded(transcoder: &Transcoder, body: &Bytes) -> http::Request<mpx_model::ModelRequest> {
    let raw = http::Request::post("/v1/chat/completions")
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(body.clone())
        .unwrap();
    transcoder.decode_http_request(raw).unwrap()
}

fn request_cases(criterion: &mut Criterion) {
    let transcoder = Transcoder::default();
    let mut group = criterion.benchmark_group("translate/request");
    for (name, body) in [
        ("long_history", chat_request(false, 200, 0)),
        ("image_4mib", chat_request(false, 2, 4 << 20)),
    ] {
        group.throughput(Throughput::Bytes(body.len() as u64));
        for target in [
            Protocol::ChatCompletions,
            Protocol::Messages,
            Protocol::Responses,
            Protocol::GenerateContent,
        ] {
            group.bench_function(format!("{name}/chat_to_{target}"), |bencher| {
                bencher.iter(|| {
                    let request = decoded(&transcoder, &body);
                    transcoder.encode_http_request(&request, target).unwrap()
                });
            });
        }
    }
    group.finish();
}

fn request_stages(criterion: &mut Criterion) {
    let transcoder = Transcoder::default();
    let mut group = criterion.benchmark_group("translate/request_stage");
    for (name, body) in [
        ("short", chat_request(false, 0, 0)),
        ("long_history", chat_request(false, 200, 0)),
        ("image_4mib", chat_request(false, 2, 4 << 20)),
    ] {
        group.throughput(Throughput::Bytes(body.len() as u64));
        group.bench_function(format!("{name}/decode_chat"), |bencher| {
            bencher.iter(|| decoded(&transcoder, &body));
        });
        let request = decoded(&transcoder, &body);
        for target in [Protocol::ChatCompletions, Protocol::Messages] {
            group.bench_function(format!("{name}/encode_{target}"), |bencher| {
                bencher.iter(|| transcoder.encode_http_request(&request, target).unwrap());
            });
            assert!(request.context().unwrap().diagnostics().is_empty());
        }
    }
    group.finish();
}

fn chat_sse(tokens: usize) -> Bytes {
    let mut payload = String::new();
    for index in 0..tokens {
        let value = json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "model",
            "choices": [{"index": 0, "delta": {"content": format!("tok{index} ")}, "finish_reason": null}],
        });
        writeln!(payload, "data: {value}\n").unwrap();
    }
    let end = json!({
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "model",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": tokens, "total_tokens": tokens + 10},
    });
    writeln!(payload, "data: {end}\n").unwrap();
    payload.push_str("data: [DONE]\n\n");
    Bytes::from(payload)
}

fn chat_whole(tokens: usize) -> Bytes {
    let mut text = String::new();
    for index in 0..tokens {
        write!(text, "tok{index} ").unwrap();
    }
    Bytes::from(
        json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": tokens, "total_tokens": tokens + 10},
        })
        .to_string(),
    )
}

/// Client protocol paths: the client speaks `client`, the upstream speaks Chat.
const fn client_path(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::Messages => "/v1/messages",
        Protocol::Responses => "/v1/responses",
        _ => "/v1/chat/completions",
    }
}

fn client_body(protocol: Protocol, stream: bool) -> Bytes {
    let body = match protocol {
        Protocol::Messages => json!({
            "model": "model", "max_tokens": 1024, "stream": stream,
            "messages": [{"role": "user", "content": "Hi"}],
        }),
        Protocol::Responses => json!({"model": "model", "stream": stream, "input": "Hi"}),
        _ => {
            json!({"model": "model", "stream": stream, "messages": [{"role": "user", "content": "Hi"}]})
        }
    };
    Bytes::from(body.to_string())
}

fn reply_cases(criterion: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let transcoder = Transcoder::default();
    let tokens = 2000;
    let mut group = criterion.benchmark_group("translate/reply");
    for stream in [true, false] {
        let upstream = if stream {
            chat_sse(tokens)
        } else {
            chat_whole(tokens)
        };
        group.throughput(Throughput::Bytes(upstream.len() as u64));
        for client in [
            Protocol::ChatCompletions,
            Protocol::Messages,
            Protocol::Responses,
        ] {
            let raw = http::Request::post(client_path(client))
                .header(http::header::CONTENT_TYPE, "application/json")
                .body(client_body(client, stream))
                .unwrap();
            let request = transcoder.decode_http_request(raw).unwrap();
            let kind = if stream { "sse" } else { "whole" };
            group.bench_function(format!("{kind}/chat_to_{client}"), |bencher| {
                bencher.to_async(&runtime).iter(|| async {
                    let PreparedHttpRequest { reply, .. } = transcoder
                        .encode_http_request(&request, Protocol::ChatCompletions)
                        .unwrap();
                    let mut response = http::Response::new(Full::new(upstream.clone()));
                    if stream {
                        response.headers_mut().insert(
                            http::header::CONTENT_TYPE,
                            http::HeaderValue::from_static("text/event-stream"),
                        );
                    }
                    let decoded = reply.decode(response).await.unwrap();
                    let encoded = reply.encode(decoded).await.unwrap();
                    encoded.into_body().collect().await.unwrap().to_bytes()
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, request_cases, request_stages, reply_cases);
criterion_main!(benches);
