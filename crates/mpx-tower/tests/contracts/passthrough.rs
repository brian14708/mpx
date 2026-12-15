use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use bytes::Bytes;
use futures_util::stream;
use http::{HeaderMap, HeaderValue, Method, Request, Response, StatusCode, Uri, header};
use http_body::Frame;
use http_body_util::{BodyExt, Full, StreamBody};
use mpx_codec::{Endpoint, RequestExt as _, RouteMatcher, Transcoder};
use mpx_model::Protocol;
use mpx_tower::{
    BoxError, Client, ClientLayer, IngressLayer, NativeRoute, Passthrough, Upstream,
    UpstreamService,
    transport::{Body, HttpTranscoder as _},
};
use tower::{Layer, ServiceExt, service_fn};

use super::{collect_body, unexpected_dispatch};

#[tokio::test]
async fn unmatched_routes_forward_raw_http_to_the_selected_upstream() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |request: Request<Body>| {
            attempts.fetch_add(1, Ordering::Relaxed);
            async move {
                assert_eq!(request.method(), Method::PATCH);
                assert_eq!(
                    request.uri(),
                    "https://upstream.example/base/files/%2F?tag=a&tag=b"
                );
                assert_eq!(request.headers().get_all("x-tag").iter().count(), 2);
                assert_eq!(
                    request.headers()[header::CONTENT_TYPE],
                    "application/octet-stream"
                );
                assert_eq!(request.headers()[header::ACCEPT_ENCODING], "gzip");
                assert_eq!(request.headers()[header::CONTENT_ENCODING], "gzip");
                for name in ["authorization", "cookie", "connection", "x-local", "host"] {
                    assert!(!request.headers().contains_key(name));
                }
                assert_eq!(collect_body(request.into_body()).await, &[0, 255][..]);

                let mut trailers = HeaderMap::new();
                trailers.insert("x-checksum", HeaderValue::from_static("checksum"));
                let frames = stream::iter([
                    Ok::<_, BoxError>(Frame::data(Bytes::from_static(&[255, 0]))),
                    Ok(Frame::trailers(trailers)),
                ]);
                Ok::<_, BoxError>(
                    Response::builder()
                        .status(StatusCode::SERVICE_UNAVAILABLE)
                        .header(header::CONTENT_TYPE, "application/octet-stream")
                        .header(header::RETRY_AFTER, "0")
                        .header(header::CONNECTION, "x-upstream-hop")
                        .header("x-upstream-hop", "local")
                        .header("x-upstream", "preserved")
                        .body(StreamBody::new(frames))
                        .unwrap(),
                )
            }
        }
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example/base"),
        ))
        .layer(transport);
    let request = Request::builder()
        .method(Method::PATCH)
        .uri("/files/%2F?tag=a&tag=b")
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::ACCEPT_ENCODING, "gzip")
        .header(header::CONTENT_ENCODING, "gzip")
        .header(header::AUTHORIZATION, "Bearer inbound")
        .header(header::COOKIE, "session=inbound")
        .header(header::HOST, "gateway.example")
        .header(header::CONNECTION, "x-local")
        .header("x-local", "remove")
        .header("x-tag", "a")
        .header("x-tag", "b")
        .body(Full::new(Bytes::from_static(&[0, 255])))
        .unwrap();
    let response = IngressLayer::new(Transcoder::default())
        .stream_passthrough_requests()
        .layer(client)
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(attempts.load(Ordering::Relaxed), 1);
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "application/octet-stream"
    );
    assert_eq!(response.headers()[header::RETRY_AFTER], "0");
    assert_eq!(response.headers()["x-upstream"], "preserved");
    assert!(!response.headers().contains_key(header::CONNECTION));
    assert!(!response.headers().contains_key("x-upstream-hop"));
    let collected = response.into_body().collect().await.unwrap();
    assert_eq!(collected.trailers().unwrap()["x-checksum"], "checksum");
    assert_eq!(collected.to_bytes(), &[255, 0][..]);
}

#[tokio::test]
async fn native_upload_forwards_provider_replies_before_upload_ends() {
    const PATH: &str = "/v1/chat/completions";
    const INPUT: &[u8] = br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"logprobs":true,"top_logprobs":1}"#;
    const OUTPUT: &[u8] = concat!(
        "data: ",
        r#"{"id":"c","object":"chat.completion.chunk","model":"m","created":1,"choices":[{"index":0,"delta":{"content":"hi"},"logprobs":{"content":[{"token":"hi","logprob":-0.25,"bytes":[104,105],"top_logprobs":[]}]},"finish_reason":"stop"}]}"#,
        "\n\ndata: [DONE]\n\n",
    ).as_bytes();
    for (status, content_type, output) in [
        (StatusCode::OK, "text/event-stream", OUTPUT),
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            "text/plain",
            b"provider response",
        ),
    ] {
        let transport = service_fn(move |mut request: Request<Body>| async move {
            assert_eq!(request.uri().path(), PATH);
            let first = request.body_mut().frame().await.unwrap().unwrap();
            assert_eq!(first.into_data().unwrap(), INPUT);
            Ok::<_, BoxError>(
                Response::builder()
                    .status(status)
                    .header(header::CONTENT_TYPE, content_type)
                    .body(Full::new(Bytes::from_static(output)))
                    .unwrap(),
            )
        });
        let client = ClientLayer::new()
            .default_upstream(Upstream::passthrough(Uri::from_static(
                "https://upstream.example",
            )))
            .layer(transport);
        let frames = futures_util::StreamExt::chain(
            stream::iter([Ok::<_, BoxError>(Frame::data(Bytes::from_static(INPUT)))]),
            stream::pending(),
        );
        let request = Request::post(PATH)
            .extension(Passthrough)
            .header(header::CONTENT_TYPE, "application/json")
            .body(StreamBody::new(frames))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            let response = IngressLayer::new(Transcoder::default())
                .stream_passthrough_requests()
                .layer(client)
                .oneshot(request)
                .await
                .unwrap();
            assert_eq!(response.status(), status);
            assert_eq!(response.headers()[header::CONTENT_TYPE], content_type);
            assert_eq!(collect_body(response.into_body()).await, output);
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn unmatched_routes_use_http_errors_for_gateway_failures() {
    let transport = service_fn(|_: Request<Body>| async {
        Ok::<_, BoxError>(Response::new(Full::new(Bytes::new())))
    });
    let client = Client::new(transport);
    let request = Request::get("/files")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let response = IngressLayer::new(Transcoder::default())
        .layer(client)
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/plain; charset=utf-8"
    );
    assert_eq!(
        collect_body(response.into_body()).await,
        "request has no upstream target"
    );
}

#[tokio::test]
async fn passthrough_only_upstream_requires_an_opaque_request() {
    let transcoder = Transcoder::default();
    let client = UpstreamService::new(service_fn(unexpected_dispatch), transcoder.clone())
        .default_upstream(Upstream::passthrough(Uri::from_static(
            "https://upstream.example",
        )));
    let request = Request::post("/v1/chat/completions")
        .body(Full::new(Bytes::from_static(
            br#"{"model":"m","messages":[{"role":"user","content":"hello"}]}"#,
        )))
        .unwrap();
    let response = IngressLayer::new(transcoder)
        .layer(client)
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
}

#[tokio::test]
async fn custom_route_forwards_native_http_through_ingress_and_client() {
    let transcoder = Transcoder::builder()
        .routes(vec![RouteMatcher::new(|parts| {
            (parts.method == Method::PUT && parts.uri.path() == "/files")
                .then(|| Endpoint::passthrough(Protocol::Messages))
        })])
        .build();
    let transport = service_fn(|request: Request<Body>| async move {
        assert_eq!(request.method(), Method::POST);
        assert_eq!(
            request.uri(),
            "https://upstream.example/v1/files?purpose=attachment"
        );
        assert_eq!(
            request.headers()[header::CONTENT_TYPE],
            "application/octet-stream"
        );
        assert_eq!(request.headers()[header::ACCEPT_ENCODING], "gzip");
        assert_eq!(request.headers()[header::CONTENT_ENCODING], "gzip");
        assert_eq!(request.headers()[header::ACCEPT], "application/json");
        assert_eq!(request.headers().get_all("x-tag").iter().count(), 2);
        assert!(!request.headers().contains_key(header::AUTHORIZATION));
        assert!(!request.headers().contains_key(header::CONNECTION));
        assert!(!request.headers().contains_key("x-forwarded-for"));
        assert_eq!(collect_body(request.into_body()).await, &[0, 255][..]);
        Ok::<_, BoxError>(
            Response::builder()
                .status(StatusCode::CREATED)
                .header(header::CONTENT_TYPE, "text/plain")
                .body(Full::new(Bytes::from_static(b"native response")))
                .expect("upstream response is valid"),
        )
    });
    let client =
        UpstreamService::new(transport, transcoder.clone()).default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example"),
        ));
    let service = IngressLayer::new(transcoder).layer(client);
    let request = Request::put("/files?key=hidden")
        .extension(
            NativeRoute::new(
                Method::POST,
                http::uri::PathAndQuery::from_static("/v1/files?purpose=attachment"),
            )
            .unwrap(),
        )
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::ACCEPT_ENCODING, "gzip")
        .header(header::CONTENT_ENCODING, "gzip")
        .header(header::AUTHORIZATION, "Bearer hidden")
        .header("x-forwarded-for", "192.0.2.1")
        .header(header::CONNECTION, "x-local")
        .header("x-local", "remove")
        .header("x-tag", "a")
        .header("x-tag", "b")
        .body(Full::new(Bytes::from_static(&[0, 255])))
        .expect("native request is valid");
    let response = service.oneshot(request).await.expect("native response");
    assert_eq!(response.status(), StatusCode::CREATED);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "text/plain");
    assert_eq!(collect_body(response.into_body()).await, "native response");
}

#[tokio::test]
async fn interaction_retrieval_preserves_resumed_events_through_transport() {
    const PATH: &str = "/v1beta/interactions/int1?include_input=true&last_event_id=e%2F1&stream=true&feature=%2F&key=hidden";
    const UPSTREAM_PATH: &str =
        "/v1/interactions/int1?include_input=true&last_event_id=e%2F1&stream=true&feature=%2F";
    let resumed = Bytes::from_static(
        b"event: step.delta\ndata: {\"event_type\":\"step.delta\",\"event_id\":\"e2\",\"index\":0,\"delta\":{\"type\":\"text\",\"text\":\"hello\"}}\n\n",
    );
    let expected = resumed.clone();
    let transport = service_fn(move |request: Request<Body>| {
        let resumed = resumed.clone();
        async move {
            assert_eq!(request.method(), Method::GET);
            assert_eq!(request.uri().host(), Some("gemini.example"));
            assert_eq!(
                request.uri().path_and_query().unwrap().as_str(),
                UPSTREAM_PATH
            );
            assert_eq!(request.headers()[header::ACCEPT], "text/event-stream");
            assert_eq!(request.headers()[header::ACCEPT_ENCODING], "gzip");
            assert_eq!(request.headers()["x-custom"], "kept");
            assert!(!request.headers().contains_key("x-forwarded-for"));
            assert!(!request.headers().contains_key("x-goog-api-key"));
            Ok::<_, BoxError>(
                Response::builder()
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Full::new(resumed))
                    .expect("upstream response is valid"),
            )
        }
    });
    let transcoder = Transcoder::default();
    let client =
        UpstreamService::new(transport, transcoder.clone()).default_upstream(Upstream::new(
            Protocol::Interactions,
            Uri::from_static("https://gemini.example"),
        ));
    let service = IngressLayer::new(transcoder.clone()).layer(client);
    let request = Request::get(PATH)
        .header(header::ACCEPT, "text/event-stream")
        .header(header::ACCEPT_ENCODING, "gzip")
        .header("x-custom", "kept")
        .header("x-forwarded-for", "192.0.2.1")
        .header("x-goog-api-key", "hidden")
        .body(Bytes::new())
        .expect("resource request is valid");
    let decoded = transcoder
        .decode_http_request(request.clone())
        .expect("resource is detected");
    let endpoint = decoded.context().unwrap().endpoint().unwrap();
    assert_eq!(endpoint.protocol(), Protocol::Interactions);
    assert!(endpoint.is_passthrough());
    assert!(endpoint.stream());
    assert!(
        transcoder
            .encode_http_request(&decoded, Protocol::Messages)
            .is_err()
    );
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::Interactions)
        .expect("resource request encodes");
    assert_eq!(encoded.wire.uri(), UPSTREAM_PATH);

    let response = service
        .oneshot(request.map(Full::new))
        .await
        .expect("resource response");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );
    assert_eq!(collect_body(response.into_body()).await, expected);
}

#[tokio::test]
async fn interaction_cancel_and_delete_preserve_upstream_status_and_body() {
    let transcoder = Transcoder::default();
    let transport = service_fn(|request: Request<Body>| async move {
        let (status, text) = match (request.method(), request.uri().path()) {
            (&Method::DELETE, "/v1/interactions/int1") => (StatusCode::NO_CONTENT, ""),
            (&Method::POST, "/v1/interactions/int1/cancel") => {
                (StatusCode::OK, r#"{"id":"int1","status":"cancelled"}"#)
            }
            other => panic!("unexpected operation {other:?}"),
        };
        Ok::<_, BoxError>(
            Response::builder()
                .status(status)
                .body(Full::new(Bytes::from_static(text.as_bytes())))
                .expect("upstream response is valid"),
        )
    });
    let client =
        UpstreamService::new(transport, transcoder.clone()).default_upstream(Upstream::new(
            Protocol::Interactions,
            Uri::from_static("https://gemini.example"),
        ));
    let service = IngressLayer::new(transcoder).layer(client);
    for (method, path, status, body) in [
        (
            Method::DELETE,
            "/v1/interactions/int1",
            StatusCode::NO_CONTENT,
            "",
        ),
        (
            Method::POST,
            "/v1beta/interactions/int1/cancel",
            StatusCode::OK,
            r#"{"id":"int1","status":"cancelled"}"#,
        ),
    ] {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .body(Full::new(Bytes::new()))
            .expect("resource request is valid");
        let response = service
            .clone()
            .oneshot(request)
            .await
            .expect("resource response");
        assert_eq!(response.status(), status);
        assert_eq!(collect_body(response.into_body()).await, body);
    }
}
