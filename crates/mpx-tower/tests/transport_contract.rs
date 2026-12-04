// Integration tests expose no library API, so item-level documentation would
// add noise without improving the public documentation.
#![allow(missing_docs)]

use std::sync::{
    Arc, Mutex as StdMutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::{
    convert::Infallible,
    future::{Future, Ready, ready},
    pin::Pin,
    task::{Context, Poll, Waker},
};

use bytes::Bytes;
use http::{Request as HttpRequest, Response as HttpResponse, StatusCode, Uri, header};
use http_body::{Body as HttpBody, Frame};
use http_body_util::{BodyExt, Full};
use mpx_protocol::{
    Body, ContentBlock, DiagnosticKind, Diagnostics, ModelRequest, ModelResponseBody, Protocol,
    Role, Translator,
};
use mpx_tower::{
    ClientConfig, ClientLayer, ContinuationOrigin, IngressLayer, ServiceError, Upstream,
    UpstreamIdentity, UpstreamService,
};
use serde_json::json;
use tower::{Layer, Service, ServiceExt, buffer::Buffer, limit::ConcurrencyLimit, service_fn};

const MESSAGES_SUCCESS: &[u8] = br#"{"id":"msg-done","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"done"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":7}}"#;

#[tokio::test]
async fn responses_retry_remembers_unsupported_cache_breakpoints_by_upstream() {
    use mpx_protocol::{CacheWriteHint, Lifetime, RequestUsageHints};
    use serde_json::Value;

    let sent = Arc::new(StdMutex::new(Vec::new()));
    let transport = service_fn({
        let sent = Arc::clone(&sent);
        move |request: HttpRequest<Body>| {
            let sent = Arc::clone(&sent);
            async move {
                let hint = request
                    .extensions()
                    .get::<RequestUsageHints>()
                    .unwrap()
                    .cache_write;
                let bytes = request.into_body().collect().await.unwrap().to_bytes();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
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
                    HttpResponse::builder()
                        .status(status)
                        .body(Full::new(Bytes::from_static(body.as_bytes())))
                        .unwrap(),
                )
            }
        }
    });
    let translator = Translator::default();
    let client = ClientLayer::new()
        .with_translator(translator.clone())
        .layer(transport);
    for origin in [
        "https://relay.example",
        "https://relay.example",
        "https://other.example",
    ] {
        use mpx_protocol::{
            Breakpoint, Message, PromptBoundary, PromptCache, PromptCacheProfile, PromptGap,
            prelude::*,
        };
        let mut request = HttpRequest::new(
            ModelRequest::builder()
                .model("gpt-5.6-sol")
                .messages(vec![
                    Message::text(Role::Developer, "Policy"),
                    Message::text(Role::User, "Transcript"),
                ])
                .build(),
        );
        let after = PromptBoundary::bind(request.body(), PromptGap::Message(0)).unwrap();
        request.body_mut().prompt_cache = Some(PromptCache {
            automatic: None,
            breakpoints: vec![Breakpoint {
                after,
                lifetime: Some(Lifetime::Minimum(43_200.try_into().unwrap())),
            }],
        });
        request
            .context_mut()
            .set_prompt_cache_profile(PromptCacheProfile::OpenAi);
        request
            .extensions_mut()
            .insert(Upstream::new(Protocol::Responses, Uri::from_static(origin)));
        let response = client.clone().oneshot(request).await.unwrap();
        assert!(matches!(
            response.into_body(),
            ModelResponseBody::Complete(_)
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

struct CountingModelService {
    calls: usize,
}

#[derive(Clone)]
struct ReadinessProbe {
    polls: Arc<AtomicUsize>,
}

struct GateBody {
    gate: Arc<Gate>,
    body: Option<Bytes>,
}

struct Gate {
    released: AtomicBool,
    waker: StdMutex<Option<Waker>>,
}

impl Service<HttpRequest<ModelRequest>> for CountingModelService {
    type Response = HttpResponse<ModelResponseBody>;
    type Error = mpx_protocol::BoxError;
    type Future = Ready<Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _request: HttpRequest<ModelRequest>) -> Self::Future {
        self.calls += 1;
        ready(Ok(HttpResponse::new(ModelResponseBody::Complete(
            mpx_protocol::ModelResponse::builder()
                .id("count")
                .model("gpt-5")
                .content(vec![ContentBlock::text(format!("call-{}", self.calls))])
                .build(),
        ))))
    }
}

impl ReadinessProbe {
    const fn new(polls: Arc<AtomicUsize>) -> Self {
        Self { polls }
    }
}

impl Service<HttpRequest<ModelRequest>> for ReadinessProbe {
    type Response = HttpResponse<ModelResponseBody>;
    type Error = mpx_protocol::BoxError;
    type Future = Ready<Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.polls.fetch_add(1, Ordering::Relaxed);
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _request: HttpRequest<ModelRequest>) -> Self::Future {
        ready(Ok(HttpResponse::new(ModelResponseBody::Complete(
            mpx_protocol::ModelResponse::builder()
                .id("probe")
                .model("gpt-5")
                .content(vec![ContentBlock::text("ok")])
                .build(),
        ))))
    }
}

impl GateBody {
    fn new(body: Bytes) -> (Self, Arc<Gate>) {
        let gate = Arc::new(Gate {
            released: AtomicBool::new(false),
            waker: StdMutex::new(None),
        });
        (
            Self {
                gate: Arc::clone(&gate),
                body: Some(body),
            },
            gate,
        )
    }
}

impl Gate {
    fn release(&self) {
        self.released.store(true, Ordering::Release);
        let waker = self.waker.lock().expect("waker lock is valid").take();
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

impl HttpBody for GateBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        if !this.gate.released.load(Ordering::Acquire) {
            *this.gate.waker.lock().expect("waker lock is valid") = Some(cx.waker().clone());
            return Poll::Pending;
        }
        Poll::Ready(this.body.take().map(|body| Ok(Frame::data(body))))
    }
}

/// Model service whose readiness requires two callers to be polling at once.
#[derive(Clone)]
struct ReadinessBarrier {
    state: Arc<StdMutex<BarrierState>>,
    arrived: bool,
}

#[derive(Default)]
struct BarrierState {
    arrived: usize,
    wakers: Vec<Waker>,
}

impl ReadinessBarrier {
    fn new() -> Self {
        Self {
            state: Arc::default(),
            arrived: false,
        }
    }
}

impl Service<HttpRequest<ModelRequest>> for ReadinessBarrier {
    type Response = HttpResponse<ModelResponseBody>;
    type Error = mpx_protocol::BoxError;
    type Future = Ready<Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        let mut state = self.state.lock().expect("barrier lock is valid");
        if !self.arrived {
            self.arrived = true;
            state.arrived += 1;
        }
        if state.arrived >= 2 {
            state.wakers.drain(..).for_each(Waker::wake);
            return Poll::Ready(Ok(()));
        }
        state.wakers.push(cx.waker().clone());
        Poll::Pending
    }

    fn call(&mut self, _request: HttpRequest<ModelRequest>) -> Self::Future {
        ready(Ok(HttpResponse::new(ModelResponseBody::Complete(
            mpx_protocol::ModelResponse::builder()
                .id("barrier")
                .model("gpt-5")
                .content(vec![ContentBlock::text("ok")])
                .build(),
        ))))
    }
}

#[tokio::test]
async fn client_retries_transient_http_errors_and_preserves_terminal_errors() {
    for (status, retry_after, repeats, expected_attempts, expected_status) in [
        (429, "0", false, 2, StatusCode::OK),
        (
            503,
            "Thu, 01 Jan 1970 00:00:00 GMT",
            true,
            2,
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (529, "0", false, 2, StatusCode::OK),
        (401, "0", true, 1, StatusCode::UNAUTHORIZED),
        (429, "120", true, 1, StatusCode::TOO_MANY_REQUESTS),
    ] {
        let attempts = Arc::new(AtomicUsize::new(0));
        let transport = service_fn({
            let attempts = Arc::clone(&attempts);
            move |request: HttpRequest<Body>| {
                assert_eq!(request.uri(), "https://upstream.example/v1/messages");
                let attempt = attempts.fetch_add(1, Ordering::Relaxed);
                async move {
                    let response = if attempt == 0 || repeats {
                        HttpResponse::builder()
                            .status(status)
                            .header(header::RETRY_AFTER, retry_after)
                            .body(Full::new(Bytes::from_static(
                                br#"{"type":"error","error":{"type":"api_error","message":"original error"}}"#,
                            )))
                            .unwrap()
                    } else {
                        HttpResponse::new(Full::new(Bytes::from_static(MESSAGES_SUCCESS)))
                    };
                    Ok::<_, mpx_protocol::BoxError>(response)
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
        let request = HttpRequest::new(ModelRequest::builder().model("claude").build());
        let response = client.oneshot(request).await.unwrap();
        assert_eq!(attempts.load(Ordering::Relaxed), expected_attempts);
        assert_eq!(response.status(), expected_status);
        if let ModelResponseBody::Error(error) = response.body() {
            assert_eq!(error.message, "original error");
            assert_eq!(response.headers()[header::RETRY_AFTER], retry_after);
            for protocol in [Protocol::Messages, Protocol::ChatCompletions] {
                let mut error_response = HttpResponse::new(ModelResponseBody::Error(error.clone()));
                *error_response.status_mut() = response.status();
                error_response.headers_mut().clone_from(response.headers());
                error_response
                    .extensions_mut()
                    .clone_from(response.extensions());
                let encoded = Translator::default()
                    .encode_response(error_response, &mpx_protocol::ClientContext::new(protocol))
                    .await
                    .unwrap();
                assert_eq!(encoded.status(), expected_status);
                assert_eq!(encoded.headers()[header::RETRY_AFTER], retry_after);
            }
        } else {
            assert!(matches!(response.body(), ModelResponseBody::Complete(_)));
        }
    }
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
                move |_: HttpRequest<Body>| {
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
                        let mut response = HttpResponse::builder()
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
            let request = HttpRequest::new(
                ModelRequest::builder()
                    .model("claude")
                    .stream(stream)
                    .build(),
            );
            let response = client.oneshot(request).await.unwrap();
            assert_eq!(attempts.load(Ordering::Relaxed), expected_attempts);
            match response.into_body() {
                ModelResponseBody::Error(error) if !stream => {
                    assert_eq!(error.message, "try later");
                }
                ModelResponseBody::Stream(events) if stream => {
                    let events = events.into_events().await.unwrap();
                    assert!(
                        matches!(events.as_slice(), [mpx_protocol::StreamEvent::Error { error }] if error.message == "try later")
                    );
                }
                body => panic!("unexpected body: {body:?}"),
            }
        }
    }
}

#[tokio::test]
async fn native_gemini_streams_continue_and_return_the_final_status() {
    for (protocol, path, paused, resumed) in [
        (
            Protocol::GenerateContent,
            "/v1beta/models/gemini:streamGenerateContent?alt=sse",
            r#"{"candidates":[{"content":{"parts":[{"text":"one"}]}}]}
{"candidates":[{"finishReason":"CONTINUATION","continuationToken":"resume+/="}]}"#,
            r#"{"candidates":[{"content":{"parts":[{"text":" two"}]},"finishReason":"STOP"}]}"#,
        ),
        (
            Protocol::Interactions,
            "/v1/interactions",
            r#"{"event_type":"interaction.created","interaction":{"id":"int_first","model":"gemini","status":"in_progress"}}
{"event_type":"step.start","index":0,"step":{"type":"model_output","content":[{"type":"text","text":"one"}]}}
{"event_type":"interaction.status_update","interaction_id":"int_first","status":"requires_continuation","continuation_token":"resume+/="}"#,
            r#"{"event_type":"interaction.created","interaction":{"id":"int_resumed","model":"gemini","status":"in_progress"}}
{"event_type":"interaction.completed","interaction":{"id":"int_last","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":" two"}]}]}}"#,
        ),
    ] {
        let attempts = Arc::new(AtomicUsize::new(0));
        let transport = service_fn({
            let attempts = Arc::clone(&attempts);
            let interactions = protocol == Protocol::Interactions;
            move |request: HttpRequest<Body>| {
                let attempt = attempts.fetch_add(1, Ordering::Relaxed);
                async move {
                    assert_eq!(request.uri().path_and_query().unwrap().as_str(), path);
                    let bytes = request.into_body().collect().await.unwrap().to_bytes();
                    let request: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                    let response = match attempt {
                        0 => paused,
                        1 => {
                            if interactions {
                                assert_eq!(request["continuation_token"], "resume+/=");
                                assert_eq!(request["store"], true);
                                assert_eq!(request["stream"], true);
                                assert!(request.get("input").is_none());
                                assert!(request.get("previous_interaction_id").is_none());
                            } else {
                                assert_eq!(request["continuationToken"], "resume+/=");
                                assert_eq!(request["contents"][0]["parts"][0]["text"], "go");
                            }
                            resumed
                        }
                        _ => panic!("unexpected continuation attempt"),
                    };
                    let mut sse = String::new();
                    for line in response.lines() {
                        sse.push_str("id: upstream-cursor\ndata: ");
                        sse.push_str(line);
                        sse.push_str("\n\n");
                    }
                    Ok::<_, mpx_protocol::BoxError>(
                        HttpResponse::builder()
                            .header(header::CONTENT_TYPE, "text/event-stream")
                            .body(Full::new(Bytes::from(sse)))
                            .unwrap(),
                    )
                }
            }
        });
        let translator = Translator::default();
        let client = ClientLayer::new()
            .default_upstream(Upstream::new(
                protocol,
                Uri::from_static("https://upstream.example"),
            ))
            .layer(transport);
        let ingress = IngressLayer::new(translator);
        #[cfg(feature = "store")]
        let bundles = Arc::new(std::sync::Mutex::new(Vec::new()));
        #[cfg(feature = "store")]
        let ingress = ingress.with_store_capture(mpx_tower::StoreCapture::from_sink({
            let bundles = Arc::clone(&bundles);
            move |bundle| bundles.lock().unwrap().push(bundle)
        }));
        let service = ingress.layer(client);
        let body: &[u8] = if protocol == Protocol::Interactions {
            br#"{"model":"gemini","input":"go","stream":true,"previous_interaction_id":"int_parent","store":true}"#
        } else {
            br#"{"contents":[{"parts":[{"text":"go"}]}]}"#
        };
        let request = HttpRequest::post(path)
            .body(Full::new(Bytes::from_static(body)))
            .unwrap();
        #[cfg(feature = "store")]
        let request = {
            let mut request = request;
            request.extensions_mut().insert(mpx_tower::CaptureScope {
                owner: "owner".into(),
                conversation: None,
            });
            request
        };
        let response = service.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let wire = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(attempts.load(Ordering::Relaxed), 2);
        #[cfg(feature = "store")]
        {
            let bundles = bundles.lock().unwrap();
            let [bundle] = bundles.as_slice() else {
                panic!("expected one bundle for the continuation")
            };
            assert_eq!(bundle.attempts.len(), 2);
            assert_eq!(bundle.attempts[0].ordinal, 0);
            assert_eq!(bundle.attempts[1].ordinal, 1);
        }
        assert!(wire.contains("\"text\":\"one\""));
        assert!(wire.contains("\"text\":\" two\""));
        assert!(!wire.contains("resume+/="));
        assert!(!wire.contains("upstream-cursor"));
        if protocol == Protocol::Interactions {
            assert_eq!(wire.matches("event: interaction.created").count(), 1);
            assert_eq!(wire.matches("event: interaction.completed").count(), 1);
            assert!(wire.contains("\"id\":\"int_last\""));
            assert!(wire.contains("\"status\":\"completed\""));
        } else {
            assert!(wire.contains("\"finishReason\":\"STOP\""));
        }
    }
}

#[tokio::test]
async fn upstream_service_rewrites_uri_and_decodes_transport_response() {
    let transport = service_fn(|request: HttpRequest<Body>| async move {
        assert_eq!(request.uri(), "https://upstream.example/base/v1/messages");
        Ok::<_, mpx_protocol::BoxError>(HttpResponse::new(Full::new(Bytes::from_static(
            br#"{"id":"msg-1","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"pong"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
        ))))
    });
    let client = UpstreamService::new(ConcurrencyLimit::new(transport, 1), Translator::default())
        .default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example/base"),
        ));
    let request = HttpRequest::new(ModelRequest::builder().model("claude").build());
    let response = client.oneshot(request).await.expect("transport succeeds");
    let diagnostics = response.extensions().get::<Diagnostics>().unwrap();
    assert!(
        diagnostics.entries().iter().any(|entry| {
            entry.kind == DiagnosticKind::Synthesized && entry.path == "max_tokens"
        })
    );
    let ModelResponseBody::Complete(response) = response.into_body() else {
        panic!("expected complete response");
    };
    assert_eq!(response.content, vec![ContentBlock::text("pong")]);
}

#[tokio::test]
async fn upstream_service_releases_transport_capacity_when_a_request_fails_before_dispatch() {
    use std::task::{Context, Poll, Waker};

    let transport = service_fn(|_: HttpRequest<Body>| async {
        Ok::<_, mpx_protocol::BoxError>(HttpResponse::new(Full::new(Bytes::new())))
    });
    let mut service =
        UpstreamService::new(ConcurrencyLimit::new(transport, 1), Translator::default());
    let mut sibling = service.clone();
    let request = HttpRequest::new(ModelRequest::builder().model("claude").build());
    let error = service
        .ready()
        .await
        .expect("transport has capacity")
        .call(request)
        .await
        .expect_err("request is missing an upstream");
    assert!(matches!(error, ServiceError::MissingUpstream));

    let mut cx = Context::from_waker(Waker::noop());
    assert!(matches!(sibling.poll_ready(&mut cx), Poll::Ready(Ok(()))));
    // Keep the failed service alive while checking the sibling's readiness.
    drop((service, sibling));
}

#[tokio::test]
async fn upstream_service_preserves_the_transport_error_source() {
    use std::io;

    let transport = service_fn(|_: HttpRequest<Body>| async {
        Err::<HttpResponse<Full<Bytes>>, _>(io::Error::from(io::ErrorKind::TimedOut))
    });
    let service =
        UpstreamService::new(transport, Translator::default()).default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example"),
        ));
    let request = HttpRequest::new(ModelRequest::builder().model("claude").build());
    let error = service
        .oneshot(request)
        .await
        .expect_err("transport times out");
    let source = std::error::Error::source(&error)
        .and_then(|source| source.downcast_ref::<io::Error>())
        .expect("typed transport error is preserved");
    assert_eq!(source.kind(), io::ErrorKind::TimedOut);
}

#[tokio::test]
async fn ingress_maps_transport_and_decode_failures_to_chat_errors() {
    use std::io;

    for (name, result, expected_status) in [
        (
            "connection reset",
            Err(io::ErrorKind::ConnectionReset),
            StatusCode::BAD_GATEWAY,
        ),
        (
            "timeout",
            Err(io::ErrorKind::TimedOut),
            StatusCode::GATEWAY_TIMEOUT,
        ),
        (
            "invalid upstream JSON",
            Ok(b"not json"),
            StatusCode::BAD_GATEWAY,
        ),
    ] {
        let transport = service_fn(move |_: HttpRequest<Body>| async move {
            result
                .map(|body| HttpResponse::new(Full::new(Bytes::from_static(body))))
                .map_err(io::Error::from)
        });
        let translator = Translator::default();
        let client =
            UpstreamService::new(transport, translator.clone()).default_upstream(Upstream::new(
                Protocol::Messages,
                Uri::from_static("https://upstream.example"),
            ));
        let service = IngressLayer::new(translator).layer(client);
        let request = HttpRequest::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from_static(
                br#"{"model":"gpt-5","messages":[{"role":"user","content":"hello"}]}"#,
            )))
            .expect("raw request is valid");
        let response = service.oneshot(request).await.expect("error is encoded");
        assert_eq!(response.status(), expected_status, "{name}");
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("error is JSON");
        assert_eq!(value["error"]["type"], "server_error", "{name}");
    }
}

#[tokio::test]
async fn upstream_rejects_base_uri_queries_instead_of_dropping_them() {
    let transport = service_fn(|_: HttpRequest<Body>| async {
        Ok::<_, mpx_protocol::BoxError>(HttpResponse::new(Full::new(Bytes::new())))
    });
    let service =
        UpstreamService::new(transport, Translator::default()).default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example/base?key=secret"),
        ));
    let request = HttpRequest::new(ModelRequest::builder().model("claude").build());
    let error = service
        .oneshot(request)
        .await
        .expect_err("base query is rejected");
    assert!(
        matches!(error, ServiceError::InvalidUpstreamUri(message) if message.contains("query"))
    );
}

#[tokio::test]
async fn ingress_translates_raw_client_http_through_model_service() {
    let translator = Translator::default();
    let inner = service_fn(|request: HttpRequest<ModelRequest>| async move {
        assert_eq!(request.body().messages[0].role, Role::User);
        Ok::<_, mpx_protocol::BoxError>(HttpResponse::new(ModelResponseBody::Complete(
            mpx_protocol::ModelResponse::builder()
                .id("resp")
                .model("gpt-5")
                .content(vec![ContentBlock::text("hello from model")])
                .build(),
        )))
    });
    let service = IngressLayer::new(translator).layer(ConcurrencyLimit::new(inner, 1));
    let request = HttpRequest::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(
            br#"{"model":"gpt-5","messages":[{"role":"user","content":"hello"}]}"#,
        )))
        .expect("raw request is valid");
    let response = service.oneshot(request).await.expect("ingress succeeds");
    assert_eq!(response.status(), 200);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("response body is valid")
        .to_bytes();
    let value: serde_json::Value = serde_json::from_slice(&bytes).expect("response is JSON");
    assert_eq!(
        value["choices"][0]["message"]["content"],
        "hello from model"
    );
}

#[tokio::test]
async fn ingress_rejects_invalid_json_with_protocol_error_shape() {
    let inner = service_fn(|_: HttpRequest<ModelRequest>| async move {
        Ok::<_, mpx_protocol::BoxError>(HttpResponse::new(ModelResponseBody::Error(
            mpx_protocol::ApiError::new(mpx_protocol::ApiErrorKind::Internal, "unused"),
        )))
    });
    let service = IngressLayer::new(Translator::default()).layer(inner);
    let request = HttpRequest::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(b"invalid json")))
        .expect("raw request is valid");
    let response = service.oneshot(request).await.expect("error is handled");
    assert_eq!(response.status(), 400);
    let value: serde_json::Value = serde_json::from_slice(
        &response
            .into_body()
            .collect()
            .await
            .expect("body is valid")
            .to_bytes(),
    )
    .expect("error is JSON");
    assert_eq!(value["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn ingress_preserves_state_for_a_buffered_non_clone_model_service() {
    let mut service = IngressLayer::new(Translator::default())
        .layer(Buffer::new(CountingModelService { calls: 0 }, 1));
    for expected in ["call-1", "call-2"] {
        let request = HttpRequest::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from_static(
                br#"{"model":"gpt-5","messages":[{"role":"user","content":"hello"}]}"#,
            )))
            .expect("raw request is valid");
        let response = ServiceExt::<HttpRequest<Full<Bytes>>>::ready(&mut service)
            .await
            .expect("ingress is ready")
            .call(request)
            .await
            .expect("ingress succeeds");
        let value: serde_json::Value = serde_json::from_slice(
            &response
                .into_body()
                .collect()
                .await
                .expect("response body is valid")
                .to_bytes(),
        )
        .expect("response is JSON");
        assert_eq!(value["choices"][0]["message"]["content"], expected);
    }
}

#[tokio::test]
async fn ingress_drives_inner_readiness_concurrently_across_requests() {
    let service = IngressLayer::new(Translator::default()).layer(ReadinessBarrier::new());
    let request = || {
        HttpRequest::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from_static(
                br#"{"model":"gpt-5","messages":[{"role":"user","content":"hello"}]}"#,
            )))
            .expect("raw request is valid")
    };
    let (first, second) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::join!(
            service.clone().oneshot(request()),
            service.clone().oneshot(request()),
        )
    })
    .await
    .expect("requests wait for readiness concurrently");
    assert_eq!(first.expect("first request succeeds").status(), 200);
    assert_eq!(second.expect("second request succeeds").status(), 200);
}

#[tokio::test]
async fn ingress_waits_for_the_body_before_polling_the_inner_service() {
    let polls = Arc::new(AtomicUsize::new(0));
    let (body, gate) = GateBody::new(Bytes::from_static(
        br#"{"model":"gpt-5","messages":[{"role":"user","content":"hello"}]}"#,
    ));
    let mut service =
        IngressLayer::new(Translator::default()).layer(ReadinessProbe::new(Arc::clone(&polls)));
    let request = HttpRequest::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .expect("raw request is valid");
    let mut future = Box::pin(
        ServiceExt::<HttpRequest<GateBody>>::ready(&mut service)
            .await
            .expect("ingress is ready")
            .call(request),
    );
    let mut cx = Context::from_waker(Waker::noop());
    assert!(matches!(future.as_mut().poll(&mut cx), Poll::Pending));
    assert_eq!(polls.load(Ordering::Relaxed), 0);
    gate.release();
    future.await.expect("ingress succeeds");
    assert_eq!(polls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn ingress_uses_a_custom_error_mapper_for_tower_errors() {
    let inner = service_fn(|_: HttpRequest<ModelRequest>| async {
        Err::<HttpResponse<ModelResponseBody>, _>(std::io::Error::from(
            std::io::ErrorKind::ConnectionReset,
        ))
    });
    let service = IngressLayer::new(Translator::default())
        .with_error_mapper(|error| {
            assert!(error.to_string().contains("connection reset"));
            mpx_protocol::ApiError::new(mpx_protocol::ApiErrorKind::RateLimit, "try later")
        })
        .layer(inner);
    let request = HttpRequest::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(
            br#"{"model":"gpt-5","messages":[{"role":"user","content":"hello"}]}"#,
        )))
        .expect("raw request is valid");
    let response = service.oneshot(request).await.expect("error is encoded");
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let value: serde_json::Value = serde_json::from_slice(
        &response
            .into_body()
            .collect()
            .await
            .expect("response body is valid")
            .to_bytes(),
    )
    .expect("response is JSON");
    assert_eq!(value["error"]["type"], "rate_limit_error");
    assert_eq!(value["error"]["message"], "try later");
}

#[tokio::test]
async fn native_continuation_requires_matching_provider_account() {
    let translator = Translator::default();
    let upstream = Upstream::new(Protocol::Responses, "https://example.test".parse().unwrap());
    let transport = service_fn(|request: HttpRequest<Body>| async move {
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(
                &request.into_body().collect().await.unwrap().to_bytes()
            )
            .unwrap()["previous_response_id"],
            "resp_parent"
        );
        Ok::<_, Infallible>(HttpResponse::new(Full::new(Bytes::from_static(
            br#"{"id":"resp_new","model":"m","status":"completed","output":[]}"#,
        ))))
    });
    let client = ClientLayer::new()
        .with_translator(translator.clone())
        .default_upstream(upstream.clone())
        .layer(transport);
    let decode = || {
        translator
            .decode_request(
                HttpRequest::post("/v1/responses")
                    .body(Bytes::from_static(br#"{"model":"m","input":"follow-up","previous_response_id":"resp_parent"}"#))
                    .unwrap(),
            )
            .unwrap()
    };
    assert!(client.clone().oneshot(decode()).await.is_err());
    let mut request = decode();
    request.extensions_mut().insert(ContinuationOrigin {
        response_id: "resp_parent".into(),
        upstream,
        identity: UpstreamIdentity("account-a".to_owned()),
    });
    request
        .extensions_mut()
        .insert(UpstreamIdentity("account-b".to_owned()));
    assert!(client.clone().oneshot(request.clone()).await.is_err());
    request
        .extensions_mut()
        .insert(UpstreamIdentity("account-a".to_owned()));
    assert!(client.oneshot(request).await.is_ok());
}

#[tokio::test]
async fn cache_capability_retry_does_not_enable_alibaba_implicit_caching() {
    use mpx_protocol::{
        AutomaticCache, Breakpoint, Message, PromptBoundary, PromptCache, PromptCacheProfile,
        PromptGap, prelude::*,
    };

    let calls = Arc::new(AtomicUsize::new(0));
    let upstream_calls = Arc::clone(&calls);
    let transport = service_fn(move |request: HttpRequest<Body>| {
        upstream_calls.fetch_add(1, Ordering::SeqCst);
        async move {
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                value["messages"][0]["content"][0]["prompt_cache_breakpoint"]["mode"],
                "explicit"
            );
            Ok::<_, Infallible>(HttpResponse::builder().status(StatusCode::BAD_REQUEST).body(Full::new(Bytes::from_static(
                br#"{"error":{"message":"Unknown parameter: prompt_cache_breakpoint","type":"invalid_request_error","param":"messages[0].content[0].prompt_cache_breakpoint"}}"#,
            ))).unwrap())
        }
    });
    let mut request = HttpRequest::new(
        ModelRequest::builder()
            .model("qwen4-max")
            .messages(vec![Message::text(Role::User, "Policy")])
            .build(),
    );
    let after = PromptBoundary::bind(
        request.body(),
        PromptGap::Part {
            message: 0,
            part: 0,
        },
    )
    .unwrap();
    request.body_mut().prompt_cache = Some(PromptCache {
        automatic: Some(AutomaticCache::Off),
        breakpoints: vec![Breakpoint {
            after,
            lifetime: None,
        }],
    });
    request
        .context_mut()
        .set_prompt_cache_profile(PromptCacheProfile::Alibaba);
    request.extensions_mut().insert(Upstream::new(
        Protocol::ChatCompletions,
        Uri::from_static("https://relay.example"),
    ));
    let response = ClientLayer::new()
        .layer(transport)
        .oneshot(request)
        .await
        .unwrap();
    assert!(matches!(response.into_body(), ModelResponseBody::Error(_)));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn cache_retry_distinguishes_root_and_inline_cache_control() {
    use mpx_protocol::{PromptCacheProfile, UpstreamScope, prelude::*};
    use serde_json::Value;

    let body = json!({"model":"claude", "max_tokens":50,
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
        let translator = Translator::default();
        let mut raw = HttpRequest::post("/v1/messages")
            .body(Bytes::from(body.to_string()))
            .unwrap();
        raw.context_mut()
            .set_source_prompt_cache_scope(scope.clone());
        raw.context_mut()
            .set_source_prompt_cache_profile(PromptCacheProfile::Anthropic);
        let request = translator.decode_request(raw).unwrap();
        let initial = translator
            .encode_request_for_upstream(&request, &scope)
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
                HttpResponse::builder()
                    .status(StatusCode::BAD_REQUEST)
                    .body(Full::new(Bytes::from(error.to_string())))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(translator.prepare_cache_retry(&request, &scope, &response));
        let retry = translator
            .encode_request_for_upstream(&request, &scope)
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
async fn cache_retry_detects_opaque_only_options_on_replay_and_reencode() {
    use mpx_protocol::{PromptCacheProfile, UpstreamScope, prelude::*};
    use serde_json::Value;

    let body = json!({"model":"gpt-6.2-sol", "input":"question",
        "prompt_cache_options":{"provider_flag":"opaque"}});
    let scope = UpstreamScope {
        protocol: Protocol::Responses,
        base_uri: "https://api.openai.com".parse().unwrap(),
        account_id: None,
    };
    for force_reencode in [false, true] {
        let translator = Translator::default();
        let mut raw = HttpRequest::post("/v1/responses")
            .body(Bytes::from(body.to_string()))
            .unwrap();
        raw.context_mut()
            .set_source_prompt_cache_scope(scope.clone());
        raw.context_mut()
            .set_source_prompt_cache_profile(PromptCacheProfile::OpenAi);
        let mut request = translator.decode_request(raw).unwrap();
        if force_reencode {
            request.context_mut().disable_replay();
        }
        let initial = translator
            .encode_request_for_upstream(&request, &scope)
            .unwrap();
        let wire: Value = serde_json::from_slice(initial.wire.body()).unwrap();
        assert_eq!(wire["prompt_cache_options"]["provider_flag"], "opaque");
        let error = json!({"error":{"type":"invalid_request_error", "param":"prompt_cache_options.provider_flag",
            "message":"Unexpected parameter"}});
        let response = initial
            .reply
            .decode(
                HttpResponse::builder()
                    .status(StatusCode::BAD_REQUEST)
                    .body(Full::new(Bytes::from(error.to_string())))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(translator.prepare_cache_retry(&request, &scope, &response));
        let retry = translator
            .encode_request_for_upstream(&request, &scope)
            .unwrap();
        let wire: Value = serde_json::from_slice(retry.wire.body()).unwrap();
        assert!(wire.get("prompt_cache_options").is_none());
    }
}
