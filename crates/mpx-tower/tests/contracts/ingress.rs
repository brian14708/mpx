use std::{
    convert::Infallible,
    future::{Future, Ready, ready},
    io::{self, Write as _},
    pin::Pin,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    task::{Context, Poll, Waker},
};

use bytes::Bytes;
use http::{Request, Response, StatusCode, Uri, header};
use http_body::{Body as HttpBody, Frame};
use http_body_util::Full;
use mpx_protocol::{
    ApiError, ApiErrorKind, ContentBlock, ModelRequest, ModelResponse, ModelResponseBody, Protocol,
    Role, Transcoder,
};
use mpx_tower::{BoxError, IngressLayer, ResponseBody, Upstream, UpstreamService, transport::Body};
use serde_json::json;
use tower::{Layer, Service, ServiceExt, buffer::Buffer, limit::ConcurrencyLimit, service_fn};

use super::{collect_json, post_json};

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

impl Service<Request<ModelRequest>> for CountingModelService {
    type Response = Response<ResponseBody>;
    type Error = BoxError;
    type Future = Ready<Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _request: Request<ModelRequest>) -> Self::Future {
        self.calls += 1;
        ready(Ok(Response::new(ResponseBody::Model(
            ModelResponseBody::Complete(
                ModelResponse::builder()
                    .id("count")
                    .model("gpt-5.6-sol")
                    .content(vec![ContentBlock::text(format!("call-{}", self.calls))])
                    .build(),
            ),
        ))))
    }
}

impl ReadinessProbe {
    const fn new(polls: Arc<AtomicUsize>) -> Self {
        Self { polls }
    }
}

impl Service<Request<ModelRequest>> for ReadinessProbe {
    type Response = Response<ResponseBody>;
    type Error = BoxError;
    type Future = Ready<Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.polls.fetch_add(1, Ordering::Relaxed);
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _request: Request<ModelRequest>) -> Self::Future {
        ready(Ok(Response::new(ResponseBody::Model(
            ModelResponseBody::Complete(
                ModelResponse::builder()
                    .id("probe")
                    .model("gpt-5.6-sol")
                    .content(vec![ContentBlock::text("ok")])
                    .build(),
            ),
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

impl Service<Request<ModelRequest>> for ReadinessBarrier {
    type Response = Response<ResponseBody>;
    type Error = BoxError;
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

    fn call(&mut self, _request: Request<ModelRequest>) -> Self::Future {
        ready(Ok(Response::new(ResponseBody::Model(
            ModelResponseBody::Complete(
                ModelResponse::builder()
                    .id("barrier")
                    .model("gpt-5.6-sol")
                    .content(vec![ContentBlock::text("ok")])
                    .build(),
            ),
        ))))
    }
}

#[tokio::test]
async fn ingress_maps_transport_and_decode_failures_to_chat_errors() {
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
        let transport = service_fn(move |_: Request<Body>| async move {
            result
                .map(|body| Response::new(Full::new(Bytes::from_static(body))))
                .map_err(io::Error::from)
        });
        let transcoder = Transcoder::default();
        let client =
            UpstreamService::new(transport, transcoder.clone()).default_upstream(Upstream::new(
                Protocol::Messages,
                Uri::from_static("https://upstream.example"),
            ));
        let service = IngressLayer::new(transcoder).layer(client);
        let request = post_json(
            "/v1/chat/completions",
            &json!({"model":"claude-sonnet-4-8","messages":[{"role":"user","content":"hello"}]}),
        );
        let response = service.oneshot(request).await.expect("error is encoded");
        assert_eq!(response.status(), expected_status, "{name}");
        let value = collect_json(response.into_body()).await;
        assert_eq!(value["error"]["type"], "server_error", "{name}");
    }
}

#[tokio::test]
async fn ingress_translates_raw_client_http_through_model_service() {
    let transcoder = Transcoder::default();
    let inner = service_fn(|request: Request<ModelRequest>| async move {
        assert_eq!(request.body().messages[0].role.value(), Some(&Role::User));
        Ok::<_, BoxError>(Response::new(ResponseBody::Model(
            ModelResponseBody::Complete(
                ModelResponse::builder()
                    .id("resp")
                    .model("gpt-5.6-sol")
                    .content(vec![ContentBlock::text("hello from model")])
                    .build(),
            ),
        )))
    });
    let service = IngressLayer::new(transcoder).layer(ConcurrencyLimit::new(inner, 1));
    let request = post_json(
        "/v1/chat/completions",
        &json!({"model":"gpt-5.6-sol","messages":[{"role":"user","content":"hello"}]}),
    );
    let response = service.oneshot(request).await.expect("ingress succeeds");
    assert_eq!(response.status(), 200);
    let value = collect_json(response.into_body()).await;
    assert_eq!(
        value["choices"][0]["message"]["content"],
        "hello from model"
    );
}

#[tokio::test]
async fn ingress_rejects_invalid_json_with_protocol_error_shape() {
    let inner = service_fn(|_: Request<ModelRequest>| async move {
        Ok::<_, BoxError>(Response::new(ResponseBody::Model(
            ModelResponseBody::Error(ApiError::new(ApiErrorKind::Internal, "unused")),
        )))
    });
    let service = IngressLayer::new(Transcoder::default()).layer(inner);
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(b"invalid json")))
        .expect("raw request is valid");
    let response = service.oneshot(request).await.expect("error is handled");
    assert_eq!(response.status(), 400);
    let value = collect_json(response.into_body()).await;
    assert_eq!(value["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn ingress_preserves_state_for_a_buffered_non_clone_model_service() {
    let mut service = IngressLayer::new(Transcoder::default())
        .layer(Buffer::new(CountingModelService { calls: 0 }, 1));
    for expected in ["call-1", "call-2"] {
        let request = post_json(
            "/v1/chat/completions",
            &json!({"model":"gpt-5.6-sol","messages":[{"role":"user","content":"hello"}]}),
        );
        let response = ServiceExt::<Request<Full<Bytes>>>::ready(&mut service)
            .await
            .expect("ingress is ready")
            .call(request)
            .await
            .expect("ingress succeeds");
        let value = collect_json(response.into_body()).await;
        assert_eq!(value["choices"][0]["message"]["content"], expected);
    }
}

#[tokio::test]
async fn ingress_drives_inner_readiness_concurrently_across_requests() {
    let service = IngressLayer::new(Transcoder::default()).layer(ReadinessBarrier::new());
    let request = || {
        post_json(
            "/v1/chat/completions",
            &json!({"model":"gpt-5.6-sol","messages":[{"role":"user","content":"hello"}]}),
        )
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
        br#"{"model":"gpt-5.6-sol","messages":[{"role":"user","content":"hello"}]}"#,
    ));
    let mut service =
        IngressLayer::new(Transcoder::default()).layer(ReadinessProbe::new(Arc::clone(&polls)));
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .expect("raw request is valid");
    let mut future = Box::pin(
        ServiceExt::<Request<GateBody>>::ready(&mut service)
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
    let inner = service_fn(|_: Request<ModelRequest>| async {
        Err::<Response<ResponseBody>, _>(io::Error::from(io::ErrorKind::ConnectionReset))
    });
    let service = IngressLayer::new(Transcoder::default())
        .with_error_mapper(|error| {
            assert!(error.to_string().contains("connection reset"));
            ApiError::new(ApiErrorKind::RateLimit, "try later")
        })
        .layer(inner);
    let request = post_json(
        "/v1/chat/completions",
        &json!({"model":"gpt-5.6-sol","messages":[{"role":"user","content":"hello"}]}),
    );
    let response = service.oneshot(request).await.expect("error is encoded");
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let value = collect_json(response.into_body()).await;
    assert_eq!(value["error"]["type"], "rate_limit_error");
    assert_eq!(value["error"]["message"], "try later");
}

async fn echo(request: Request<Full<Bytes>>) -> Response<Body> {
    IngressLayer::new(Transcoder::default())
        .layer(service_fn(async |request: Request<ModelRequest>| {
            let text = request
                .body()
                .messages
                .first()
                .and_then(|message| message.content.first())
                .map_or_else(String::new, |block| match block {
                    ContentBlock::Text { text, .. } => text.clone(),
                    _ => String::new(),
                });
            Ok::<_, Infallible>(Response::new(ResponseBody::Model(
                ModelResponseBody::Complete(
                    ModelResponse::builder()
                        .id("r")
                        .model("m")
                        .content(vec![ContentBlock::text(text)])
                        .build(),
                ),
            )))
        }))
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
        let response = echo(encoded_request(encoding, json.as_bytes())).await;
        assert_eq!(response.status(), StatusCode::OK, "{encoding}");
        let body = collect_json(response.into_body()).await;
        assert_eq!(
            body["choices"][0]["message"]["content"], "compressed hello",
            "{encoding}"
        );
    }
}

#[tokio::test]
async fn unsupported_request_encodings_return_a_client_error() {
    let response = echo(encoded_request("br", b"{}")).await;
    assert!(response.status().is_client_error());
}
