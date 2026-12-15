//! Release-mode redaction benchmark with an in-process upstream.

use mpx_tower::transport::{Body, ResponsesSocket};
use std::fmt::Write as _;

use bytes::Bytes;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use futures_util::{StreamExt, pin_mut};
use http::{Request, Response, Uri, header};
use http_body_util::{BodyExt, Full};
use mpx_codec::Transcoder;
use mpx_model::Protocol;
use mpx_redact::{Matcher, Replacement, Rules};
use mpx_tower::{BoxError, IngressLayer, RedactionLayer, Upstream, UpstreamService};
use serde_json::{Value, json};
use tower::{ServiceBuilder, ServiceExt, service_fn};

fn marker_replacement() -> Replacement {
    Replacement::marker("SECRET").unwrap()
}

fn gateway_cases(criterion: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let transcoder = Transcoder::default();
    let text = "ordinary text private-000001. ".repeat(136);
    let rules = Rules::new([(Matcher::literal("private-000001"), marker_replacement())]);
    let mut group = criterion.benchmark_group("redaction/gateway");
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let prompt: Value = serde_json::from_slice(&bytes).unwrap();
        let content = prompt["messages"][0]["content"].as_str().unwrap();
        let mut payload = String::new();
        for chunk in content.as_bytes().chunks(64) {
            let chunk = std::str::from_utf8(chunk).unwrap();
            let value = json!({
                "id": "mock",
                "model": "model",
                "choices": [{"index": 0, "delta": {"content": chunk}}],
            });
            writeln!(&mut payload, "data: {value}\n").unwrap();
        }
        payload.push_str("data: [DONE]\n\n");
        Ok::<_, BoxError>(
            Response::builder()
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Full::new(Bytes::from(payload)))
                .unwrap(),
        )
    });
    let service = ServiceBuilder::new()
        .layer(IngressLayer::new(transcoder.clone()))
        .layer(RedactionLayer::new(rules))
        .service(
            UpstreamService::new(transport, transcoder).default_upstream(Upstream::new(
                Protocol::ChatCompletions,
                Uri::from_static("https://mock.invalid"),
            )),
        );
    let input = Bytes::from(
        json!({
            "model": "model",
            "stream": true,
            "messages": [{"role": "user", "content": text}],
        })
        .to_string(),
    );
    let run = || async {
        let request = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(input.clone()))
            .unwrap();
        let response = service.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), 200);
        response.into_body().collect().await.unwrap().to_bytes()
    };
    let output = runtime.block_on(run());
    assert!(!std::str::from_utf8(&output).unwrap().contains("{{SECRET_"));
    group.throughput(Throughput::Bytes(input.len() as u64));
    group.bench_function("sse", |bencher| {
        bencher.to_async(&runtime).iter(run);
    });
    group.finish();
}

fn sse_decode_cases(criterion: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let socket = ResponsesSocket::new(1 << 20);
    let mut group = criterion.benchmark_group("sse_decode");
    for (name, count, length) in [("small", 128, 64), ("large", 16, 64 * 1024)] {
        let frame = format!("data: {}\n\n", "a".repeat(length));
        let input = Bytes::from(frame.repeat(count));
        let decode = || async {
            let body = Full::new(input.clone())
                .map_err(|never| match never {})
                .boxed();
            let frames = socket.frames(Response::new(body));
            pin_mut!(frames);
            let mut decoded_bytes = 0;
            while let Some(frame) = frames.next().await {
                decoded_bytes += frame.unwrap().len();
            }
            decoded_bytes
        };
        assert_eq!(runtime.block_on(decode()), count * length);
        group.throughput(Throughput::Bytes(input.len() as u64));
        group.bench_function(BenchmarkId::new("decode", name), |bencher| {
            bencher.to_async(&runtime).iter(decode);
        });
    }
    group.finish();
}

criterion_group!(benches, gateway_cases, sse_decode_cases);
criterion_main!(benches);
