use std::{
    convert::Infallible,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use bytes::Bytes;
use futures_util::stream;
use http::{Request, Response, StatusCode, Uri, header};
use http_body::Frame;
use http_body_util::{Full, StreamBody};
use mpx_codec::{ClientContext, ModelResponseBody, RequestExt as _, Transcoder, UpstreamScope};
use mpx_model::{
    CacheWriteHint, Message, ModelRequest, PromptCachePolicy, Protocol, RequestUsageHints, Role,
    StreamEvent,
    prompt_cache::{Breakpoint, Lifetime, PromptBoundary, PromptGap},
};
use mpx_tower::{
    BoxError, ClientConfig, ClientLayer, Upstream,
    transport::{Body, HttpReply as _, HttpTranscoder as _},
};
use serde_json::{Value, json};
use tower::{Layer, ServiceExt, limit::ConcurrencyLimit, service_fn};

use super::{MESSAGES_SUCCESS, body, collect_json};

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
    let request = Request::new(ModelRequest::builder().model("m").stream(true).build());
    let response = client.oneshot(request).await.unwrap();
    assert!(matches!(
        response.body(),
        mpx_tower::ResponseBody::Model(ModelResponseBody::Stream(_))
    ));
    assert_eq!(response.headers()["x-request-id"], "req_slow");
    assert_eq!(attempts.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn client_retries_transient_http_errors_and_preserves_terminal_errors() {
    for (status, header_name, retry_after, repeats, expected_attempts, expected_status) in [
        (429, "retry-after", "0", false, 2, StatusCode::OK),
        (429, "retry-after-ms", "5", false, 2, StatusCode::OK),
        (429, "retry-after", "0.01", false, 2, StatusCode::OK),
        (
            503,
            "retry-after",
            "Thu, 01 Jan 1970 00:00:00 GMT",
            true,
            2,
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (529, "retry-after", "0", false, 2, StatusCode::OK),
        (401, "retry-after", "0", true, 1, StatusCode::UNAUTHORIZED),
        (
            429,
            "retry-after",
            "120",
            true,
            1,
            StatusCode::TOO_MANY_REQUESTS,
        ),
    ] {
        let attempts = Arc::new(AtomicUsize::new(0));
        let transport = service_fn({
            let attempts = Arc::clone(&attempts);
            move |request: Request<Body>| {
                assert_eq!(request.uri(), "https://upstream.example/v1/messages");
                let attempt = attempts.fetch_add(1, Ordering::Relaxed);
                async move {
                    let response = if attempt == 0 || repeats {
                        Response::builder()
                            .status(status)
                            .header(header_name, retry_after)
                            .body(Full::new(Bytes::from_static(
                                br#"{"type":"error","error":{"type":"api_error","message":"original error"}}"#,
                            )))
                            .unwrap()
                    } else {
                        Response::new(Full::new(Bytes::from_static(MESSAGES_SUCCESS)))
                    };
                    Ok::<_, BoxError>(response)
                }
            }
        });
        let client = ClientLayer::new()
            .default_upstream(Upstream::new(
                Protocol::Messages,
                Uri::from_static("https://upstream.example"),
            ))
            .with_config(ClientConfig {
                retry_limit: 1,
                ..ClientConfig::default()
            })
            .layer(ConcurrencyLimit::new(transport, 1));
        let request = Request::new(ModelRequest::builder().model("claude-sonnet-4-8").build());
        let response = client.oneshot(request).await.unwrap();
        assert_eq!(
            attempts.load(Ordering::Relaxed),
            expected_attempts,
            "{status} {header_name}={retry_after}"
        );
        assert_eq!(response.status(), expected_status);
        if let mpx_tower::ResponseBody::Model(ModelResponseBody::Error(error)) = response.body() {
            assert_eq!(error.message, "original error");
            assert_eq!(response.headers()[header_name], retry_after);
            for protocol in [Protocol::Messages, Protocol::ChatCompletions] {
                let mut error_response = Response::new(ModelResponseBody::Error(error.clone()));
                *error_response.status_mut() = response.status();
                error_response.headers_mut().clone_from(response.headers());
                error_response
                    .extensions_mut()
                    .clone_from(response.extensions());
                let encoded = Transcoder::default()
                    .encode_response(error_response, &ClientContext::new(protocol))
                    .await
                    .unwrap();
                assert_eq!(encoded.status(), expected_status);
                assert_eq!(encoded.headers()[header_name], retry_after);
            }
        } else {
            assert!(matches!(
                response.body(),
                mpx_tower::ResponseBody::Model(ModelResponseBody::Complete(_))
            ));
        }
    }
}

#[tokio::test]
async fn aborting_a_client_during_retry_backoff_prevents_another_dispatch() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let (dispatched, mut first_dispatch) = tokio::sync::mpsc::unbounded_channel();
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |_: Request<Body>| {
            attempts.fetch_add(1, Ordering::Relaxed);
            let _ = dispatched.send(());
            async move {
                Ok::<_, BoxError>(
                    Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .header("retry-after-ms", "200")
                        .body(Full::new(Bytes::from_static(
                            br#"{"type":"error","error":{"type":"api_error","message":"try later"}}"#,
                        )))
                        .unwrap(),
                )
            }
        }
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example"),
        ))
        .with_config(ClientConfig {
            retry_limit: 1,
            continuation_limit: 0,
            ..ClientConfig::default()
        })
        .layer(transport);
    let request = Request::new(ModelRequest::builder().model("claude-sonnet-4-8").build());
    let task = tokio::spawn(client.oneshot(request));
    first_dispatch.recv().await.unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    tokio::time::sleep(Duration::from_millis(300)).await;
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
    let request = Request::new(ModelRequest::builder().model("m").build());
    client.oneshot(request).await.unwrap();
    attempts.load(Ordering::Relaxed)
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

#[tokio::test]
async fn client_honors_provider_retry_delays_for_buffered_and_pre_content_errors() {
    for stream in [false, true] {
        for (retry_after, header, expected_attempts) in
            [(120, None, 1), (0, None, 2), (120, Some("0"), 2)]
        {
            let attempts = Arc::new(AtomicUsize::new(0));
            let transport = service_fn({
                let attempts = Arc::clone(&attempts);
                move |_: Request<Body>| {
                    attempts.fetch_add(1, Ordering::Relaxed);
                    async move {
                        let error = json!({"type":"error","error":{
                            "type":"rate_limit_error", "message":"try later", "retry_after":retry_after
                        }});
                        let (status, content_type, body) = if stream {
                            (
                                200,
                                "text/event-stream",
                                format!("event: error\ndata: {error}\n\n"),
                            )
                        } else {
                            (429, "application/json", error.to_string())
                        };
                        let mut response = Response::builder()
                            .status(status)
                            .header(header::CONTENT_TYPE, content_type);
                        if let Some(value) = header {
                            response = response.header(header::RETRY_AFTER, value);
                        }
                        response.body(Full::new(Bytes::from(body)))
                    }
                }
            });
            let client = ClientLayer::new()
                .default_upstream(Upstream::new(
                    Protocol::Messages,
                    Uri::from_static("https://upstream.example"),
                ))
                .with_config(ClientConfig {
                    retry_limit: 1,
                    ..ClientConfig::default()
                })
                .layer(transport);
            let request = Request::new(
                ModelRequest::builder()
                    .model("claude-sonnet-4-8")
                    .stream(stream)
                    .build(),
            );
            let response = client.oneshot(request).await.unwrap();
            assert_eq!(attempts.load(Ordering::Relaxed), expected_attempts);
            match response.into_body() {
                mpx_tower::ResponseBody::Model(ModelResponseBody::Error(error)) if !stream => {
                    assert_eq!(error.message, "try later");
                }
                mpx_tower::ResponseBody::Model(ModelResponseBody::Stream(events)) if stream => {
                    let events = events.into_events().await.unwrap();
                    assert!(
                        matches!(events.as_slice(), [StreamEvent::Error { error }] if error.message == "try later")
                    );
                }
                body => panic!("unexpected body: {body:?}"),
            }
        }
    }
}

#[tokio::test]
async fn responses_retry_remembers_unsupported_cache_breakpoints_by_upstream() {
    let sent = Arc::new(StdMutex::new(Vec::new()));
    let transport = service_fn({
        let sent = Arc::clone(&sent);
        move |request: Request<Body>| {
            let sent = Arc::clone(&sent);
            async move {
                let hint = request
                    .extensions()
                    .get::<RequestUsageHints>()
                    .unwrap()
                    .cache_write;
                let body = collect_json(request.into_body()).await;
                let marked = body["input"][0]["content"][0]
                    .get("prompt_cache_breakpoint")
                    .is_some();
                sent.lock().unwrap().push((body, hint));
                let (status, body) = if marked {
                    (
                        StatusCode::BAD_REQUEST,
                        r#"{"error":{"message":"Unknown parameter: prompt_cache_breakpoint","type":"invalid_request_error","param":"input[0].content[0].prompt_cache_breakpoint"}}"#,
                    )
                } else {
                    (
                        StatusCode::OK,
                        r#"{"id":"resp_done","model":"gpt-5.6-sol","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"done"}]}],"usage":{"input_tokens":5,"output_tokens":7}}"#,
                    )
                };
                Ok::<_, Infallible>(
                    Response::builder()
                        .status(status)
                        .body(Full::new(Bytes::from_static(body.as_bytes())))
                        .unwrap(),
                )
            }
        }
    });
    let transcoder = Transcoder::default();
    let client = ClientLayer::new()
        .with_transcoder(transcoder)
        .layer(transport);
    for origin in [
        "https://relay.example",
        "https://relay.example",
        "https://other.example",
    ] {
        let mut request = Request::new(
            ModelRequest::builder()
                .model("gpt-5.6-sol")
                .messages(vec![
                    Message::text(Role::System, "Policy"),
                    Message::text(Role::User, "Transcript"),
                ])
                .build(),
        );
        let after = PromptBoundary::bind(request.body(), PromptGap::Message(0)).unwrap();
        request.body_mut().prompt_cache = Some(
            PromptCachePolicy::builder()
                .breakpoints(vec![
                    Breakpoint::builder()
                        .after(after)
                        .lifetime(Lifetime::Minimum(43_200.try_into().unwrap()))
                        .build(),
                ])
                .build(),
        );
        request
            .extensions_mut()
            .insert(Upstream::new(Protocol::Responses, Uri::from_static(origin)));
        let response = client.clone().oneshot(request).await.unwrap();
        assert!(matches!(
            response.into_body(),
            mpx_tower::ResponseBody::Model(ModelResponseBody::Complete(_))
        ));
    }
    let sent = sent.lock().unwrap();
    assert_eq!(sent.len(), 5);
    for ((body, hint), marked) in sent.iter().zip([true, false, false, true, false]) {
        assert_eq!(
            *hint,
            if marked {
                CacheWriteHint::Mixed
            } else {
                CacheWriteHint::Uniform { seconds: 1_800 }
            }
        );
        assert_eq!(body["input"][0]["content"][0]["text"], "Policy");
        assert_eq!(
            body["input"][0]["content"][0]
                .get("prompt_cache_breakpoint")
                .is_some(),
            marked
        );
    }
}

#[tokio::test]
async fn cache_retry_distinguishes_root_and_inline_cache_control() {
    let body = json!({"model":"claude-sonnet-4-8", "max_tokens":50, "stream":false,
        "cache_control":{"type":"ephemeral"},
        "messages":[{"role":"user","content":[{"type":"text", "text":"hello",
            "cache_control":{"type":"ephemeral"}}]}]});
    let scope = UpstreamScope {
        protocol: Protocol::Messages,
        base_uri: "https://api.anthropic.com".parse().unwrap(),
        account_id: None,
    };
    for (param, drops_root) in [
        ("cache_control", true),
        ("/messages/0/content/0/cache_control", false),
    ] {
        let transcoder = Transcoder::default();
        let mut raw = Request::post("/v1/messages")
            .body(Bytes::from(body.to_string()))
            .unwrap();
        raw.context_mut()
            .set_source_prompt_cache_scope(scope.clone());
        let request = transcoder.decode_http_request(raw).unwrap();
        let initial = transcoder
            .encode_http_request_for_upstream(&request, &scope)
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(initial.wire.body()).unwrap(),
            body
        );
        let error = json!({"error":{"type":"invalid_request_error", "param":param,
            "message":"Unsupported field: cache_control"}});
        let response = initial
            .reply
            .decode(
                Response::builder()
                    .status(StatusCode::BAD_REQUEST)
                    .body(Full::new(Bytes::from(error.to_string())))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(matches!(
            response.body(),
            mpx_tower::ResponseBody::Model(ModelResponseBody::Error(_))
        ));
        assert!(transcoder.prepare_cache_retry(&request, response.extensions()));
        let retry = transcoder
            .encode_http_request_for_upstream(&request, &scope)
            .unwrap();
        let wire: Value = serde_json::from_slice(retry.wire.body()).unwrap();
        assert_eq!(wire.get("cache_control").is_none(), drops_root);
        assert_eq!(
            wire["messages"][0]["content"][0]
                .get("cache_control")
                .is_some(),
            drops_root
        );
    }
}

#[tokio::test]
async fn cache_retry_detects_opaque_only_options() {
    let body = json!({"model":"gpt-6.2-sol", "input":"question",
        "prompt_cache_options":{"provider_flag":"opaque"}});
    let scope = UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://api.openai.com".parse().unwrap(),
        account_id: None,
    };
    let transcoder = Transcoder::default();
    let mut raw = Request::post("/v1/responses")
        .body(Bytes::from(body.to_string()))
        .unwrap();
    raw.context_mut()
        .set_source_prompt_cache_scope(scope.clone());
    let request = transcoder.decode_http_request(raw).unwrap();
    let initial = transcoder
        .encode_http_request_for_upstream(&request, &scope)
        .unwrap();
    let wire: Value = serde_json::from_slice(initial.wire.body()).unwrap();
    assert_eq!(wire["prompt_cache_options"]["provider_flag"], "opaque");
    let error = json!({"error":{"type":"invalid_request_error", "param":"prompt_cache_options.provider_flag",
            "message":"Unexpected parameter"}});
    let response = initial
        .reply
        .decode(
            Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::from(error.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(matches!(
        response.body(),
        mpx_tower::ResponseBody::Model(ModelResponseBody::Error(_))
    ));
    assert!(transcoder.prepare_cache_retry(&request, response.extensions()));
    let retry = transcoder
        .encode_http_request_for_upstream(&request, &scope)
        .unwrap();
    let wire: Value = serde_json::from_slice(retry.wire.body()).unwrap();
    assert!(wire.get("prompt_cache_options").is_none());
}
