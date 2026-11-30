use std::{
    convert::Infallible,
    io::Write as _,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use bytes::Bytes;
use futures_util::stream;
use http::{Request, Response, StatusCode, header};
use http_body::Frame;
use http_body_util::{Full, StreamBody};
use mpx_protocol::{Body, BoxError, ModelResponseBody, Protocol, Translator};
use mpx_tower::{ClientConfig, ClientLayer, IngressLayer, Upstream};
use serde_json::json;
use tower::{Layer, ServiceExt, service_fn};

use super::{body, collect_json};

const CHAT_SUCCESS: &[u8] = br#"{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;

#[tokio::test]
async fn streams_commit_after_the_first_event_timeout() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |_: Request<Body>| {
            attempts.fetch_add(1, Ordering::Relaxed);
            async move {
                // Headers arrive at once; the first event never does.
                let frames = stream::pending::<Result<Frame<Bytes>, Infallible>>();
                Ok::<_, Infallible>(
                    Response::builder()
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .header("x-request-id", "req_slow")
                        .body(StreamBody::new(frames))
                        .unwrap(),
                )
            }
        }
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::ChatCompletions,
            "https://example.test".parse().unwrap(),
        ))
        .with_config(ClientConfig {
            first_event_timeout: Duration::from_millis(20),
            ..ClientConfig::default()
        })
        .layer(transport);
    let request = Request::new(
        mpx_protocol::ModelRequest::builder()
            .model("m")
            .stream(true)
            .build(),
    );
    let response = client.oneshot(request).await.unwrap();
    assert!(matches!(response.body(), ModelResponseBody::Stream(_)));
    assert_eq!(response.headers()["x-request-id"], "req_slow");
    assert_eq!(attempts.load(Ordering::Relaxed), 1);
}

async fn attempts_for(status: StatusCode, headers: &[(&str, &str)], error: &'static str) -> usize {
    let attempts = Arc::new(AtomicUsize::new(0));
    let headers = headers
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect::<Vec<_>>();
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |_: Request<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            let headers = headers.clone();
            async move {
                let response = if attempt == 0 {
                    let mut builder = Response::builder().status(status);
                    for (name, value) in headers {
                        builder = builder.header(name, value);
                    }
                    builder.body(body(error))
                } else {
                    Response::builder().body(body(CHAT_SUCCESS))
                };
                Ok::<_, BoxError>(response.unwrap())
            }
        }
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::ChatCompletions,
            "https://example.test".parse().unwrap(),
        ))
        .layer(transport);
    let request = Request::new(mpx_protocol::ModelRequest::builder().model("m").build());
    client.oneshot(request).await.unwrap();
    attempts.load(Ordering::Relaxed)
}

#[tokio::test]
async fn retry_after_accepts_milliseconds_fractions_and_dates() {
    let rate = r#"{"error":{"message":"Rate limit reached for requests per minute","type":"requests","code":"rate_limit_exceeded"}}"#;
    let past = httpdate::fmt_http_date(std::time::SystemTime::UNIX_EPOCH);
    for headers in [
        vec![("retry-after-ms", "5")],
        vec![("retry-after", "0.01")],
        vec![("retry-after", past.as_str())],
        // A delay past the cap goes to the caller instead.
    ] {
        assert_eq!(
            attempts_for(StatusCode::TOO_MANY_REQUESTS, &headers, rate).await,
            2,
            "{headers:?}"
        );
    }
    assert_eq!(
        attempts_for(
            StatusCode::TOO_MANY_REQUESTS,
            &[("retry-after-ms", "120000.5")],
            rate
        )
        .await,
        1
    );
}

#[tokio::test]
async fn exhausted_quota_is_not_retried() {
    for error in [
        r#"{"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","code":"insufficient_quota"}}"#,
        r#"{"error":{"message":"Your credit balance is too low","type":"invalid_request_error"}}"#,
    ] {
        assert_eq!(
            attempts_for(
                StatusCode::TOO_MANY_REQUESTS,
                &[("retry-after", "0")],
                error
            )
            .await,
            1,
            "{error}"
        );
    }
    let per_minute = r#"{"error":{"message":"Quota exceeded for requests per minute","type":"rate_limit_error"}}"#;
    assert_eq!(
        attempts_for(
            StatusCode::TOO_MANY_REQUESTS,
            &[("retry-after", "0")],
            per_minute
        )
        .await,
        2
    );
}

async fn echo(limit: usize, request: Request<Full<Bytes>>) -> Response<Body> {
    IngressLayer::new(Translator::default())
        .max_body_bytes(limit)
        .layer(service_fn(
            async |request: Request<mpx_protocol::ModelRequest>| {
                let text = request
                    .body()
                    .messages
                    .first()
                    .and_then(|message| message.content.first())
                    .map_or_default(|block| match block {
                        mpx_protocol::ContentBlock::Text { text, .. } => text.clone(),
                        _ => String::new(),
                    });
                Ok::<_, Infallible>(Response::new(ModelResponseBody::Complete(
                    mpx_protocol::ModelResponse::builder()
                        .id("r")
                        .model("m")
                        .content(vec![mpx_protocol::ContentBlock::text(text)])
                        .build(),
                )))
            },
        ))
        .oneshot(request)
        .await
        .unwrap()
}

fn encoded_request(encoding: &str, json: &[u8]) -> Request<Full<Bytes>> {
    let compressed = match encoding {
        "zstd" => {
            let (first, second) = json.split_at(json.len() / 2);
            let mut body = zstd::bulk::compress(first, 1).unwrap();
            body.extend_from_slice(b"\x50\x2a\x4d\x18\x01\0\0\0x");
            body.extend(zstd::bulk::compress(second, 1).unwrap());
            body
        }
        "gzip" => {
            let mut encoder =
                flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            encoder.write_all(json).unwrap();
            encoder.finish().unwrap()
        }
        "deflate" => {
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
            encoder.write_all(json).unwrap();
            encoder.finish().unwrap()
        }
        _ => json.to_vec(),
    };
    Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, encoding)
        .body(Full::new(Bytes::from(compressed)))
        .unwrap()
}

#[tokio::test]
async fn compressed_request_bodies_are_decoded_at_ingress() {
    let json =
        json!({"model":"m","messages":[{"role":"user","content":"compressed hello"}]}).to_string();
    for encoding in ["zstd", "gzip", "deflate", "identity"] {
        let response = echo(1 << 20, encoded_request(encoding, json.as_bytes())).await;
        assert_eq!(response.status(), StatusCode::OK, "{encoding}");
        let body = collect_json(response.into_body()).await;
        assert_eq!(
            body["choices"][0]["message"]["content"], "compressed hello",
            "{encoding}"
        );
    }
}

#[tokio::test]
async fn the_body_limit_applies_after_decompression() {
    let filler = "x".repeat(64 * 1024);
    let json = json!({"model":"m","messages":[{"role":"user","content":filler}]}).to_string();
    for encoding in ["zstd", "gzip"] {
        let response = echo(16 * 1024, encoded_request(encoding, json.as_bytes())).await;
        assert_eq!(
            response.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "{encoding}"
        );
    }
    let response = echo(1 << 20, encoded_request("br", json.as_bytes())).await;
    assert!(response.status().is_client_error());
}
