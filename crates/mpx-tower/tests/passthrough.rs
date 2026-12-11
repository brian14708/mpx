// Integration tests expose no library API.
#![allow(missing_docs)]

use mpx_tower::transport::Body;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use bytes::Bytes;
use futures_util::stream;
use http::{
    HeaderMap, HeaderValue, Method, Request as HttpRequest, Response as HttpResponse, StatusCode,
    Uri, header,
};
use http_body::Frame;
use http_body_util::{BodyExt, Full, StreamBody};
use tower::{Layer, ServiceExt, service_fn};

use mpx_protocol::{BoxError, Endpoint, Protocol, Route, Translator};
use mpx_tower::{
    Client, ClientLayer, IngressLayer, NativeRoute, Passthrough, Upstream, UpstreamService,
};

#[tokio::test]
async fn unmatched_routes_forward_raw_http_to_the_selected_upstream() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |request: HttpRequest<Body>| {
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
                for name in ["authorization", "cookie", "connection", "x-local", "host"] {
                    assert!(!request.headers().contains_key(name));
                }
                assert_eq!(
                    request.into_body().collect().await.unwrap().to_bytes(),
                    &[0, 255][..]
                );

                let mut trailers = HeaderMap::new();
                trailers.insert("x-checksum", HeaderValue::from_static("checksum"));
                let frames = stream::iter([
                    Ok::<_, BoxError>(Frame::data(Bytes::from_static(&[255, 0]))),
                    Ok(Frame::trailers(trailers)),
                ]);
                Ok::<_, BoxError>(
                    HttpResponse::builder()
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
    let request = HttpRequest::builder()
        .method(Method::PATCH)
        .uri("/files/%2F?tag=a&tag=b")
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::AUTHORIZATION, "Bearer inbound")
        .header(header::COOKIE, "session=inbound")
        .header(header::HOST, "gateway.example")
        .header(header::CONNECTION, "x-local")
        .header("x-local", "remove")
        .header("x-tag", "a")
        .header("x-tag", "b")
        .body(Full::new(Bytes::from_static(&[0, 255])))
        .unwrap();
    let response = IngressLayer::new(Translator::default())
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
async fn native_upload_can_receive_a_response_before_the_client_finishes_sending() {
    let transport = service_fn(|mut request: HttpRequest<Body>| async move {
        assert_eq!(request.uri().path(), "/v1/chat/completions");
        let first = request.body_mut().frame().await.unwrap().unwrap();
        assert_eq!(first.into_data().unwrap(), "upload prefix");
        Ok::<_, BoxError>(
            HttpResponse::builder()
                .status(StatusCode::UNPROCESSABLE_ENTITY)
                .body(Full::new(Bytes::from_static(b"provider response")))
                .unwrap(),
        )
    });
    let client = ClientLayer::new()
        .default_upstream(Upstream::passthrough(Uri::from_static(
            "https://upstream.example",
        )))
        .layer(transport);
    let frames = futures_util::StreamExt::chain(
        stream::iter([Ok::<_, BoxError>(Frame::data(Bytes::from_static(
            b"upload prefix",
        )))]),
        stream::pending(),
    );
    let request = HttpRequest::post("/v1/chat/completions")
        .extension(Passthrough)
        .body(StreamBody::new(frames))
        .unwrap();
    let response = tokio::time::timeout(
        Duration::from_secs(2),
        IngressLayer::new(Translator::default())
            .stream_passthrough_requests()
            .layer(client)
            .oneshot(request),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        response.into_body().collect().await.unwrap().to_bytes(),
        "provider response"
    );
}

#[tokio::test]
async fn unmatched_routes_use_http_errors_for_gateway_failures() {
    let transport = service_fn(|_: HttpRequest<Body>| async {
        Ok::<_, BoxError>(HttpResponse::new(Full::new(Bytes::new())))
    });
    let client = Client::new(transport);
    let request = HttpRequest::get("/files")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let response = IngressLayer::new(Translator::default())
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
        response.into_body().collect().await.unwrap().to_bytes(),
        "request has no upstream target"
    );
}

#[tokio::test]
async fn passthrough_only_upstream_requires_an_opaque_request() {
    let transport = service_fn(
        async |_: HttpRequest<Body>| -> Result<HttpResponse<Full<Bytes>>, BoxError> {
            panic!("a model request requires a model upstream");
        },
    );
    let translator = Translator::default();
    let client = UpstreamService::new(transport, translator.clone()).default_upstream(
        Upstream::passthrough(Uri::from_static("https://upstream.example")),
    );
    let request = HttpRequest::post("/v1/chat/completions")
        .body(Full::new(Bytes::from_static(
            br#"{"model":"m","messages":[{"role":"user","content":"hello"}]}"#,
        )))
        .unwrap();
    let response = IngressLayer::new(translator)
        .layer(client)
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
}

#[tokio::test]
async fn custom_route_forwards_native_http_through_ingress_and_client() {
    let translator = Translator::builder()
        .routes(vec![Route::new(|parts| {
            (parts.method == Method::PUT && parts.uri.path() == "/files")
                .then(|| Endpoint::passthrough(Protocol::Messages))
        })])
        .build();
    let transport = service_fn(|request: HttpRequest<Body>| async move {
        assert_eq!(request.method(), Method::POST);
        assert_eq!(
            request.uri(),
            "https://upstream.example/v1/files?purpose=attachment"
        );
        assert_eq!(
            request.headers()[header::CONTENT_TYPE],
            "application/octet-stream"
        );
        assert!(!request.headers().contains_key(header::AUTHORIZATION));
        assert_eq!(
            request
                .into_body()
                .collect()
                .await
                .expect("native request body")
                .to_bytes(),
            &[0, 255][..],
        );
        Ok::<_, BoxError>(
            HttpResponse::builder()
                .status(StatusCode::CREATED)
                .header(header::CONTENT_TYPE, "text/plain")
                .body(Full::new(Bytes::from_static(b"native response")))
                .expect("upstream response is valid"),
        )
    });
    let client =
        UpstreamService::new(transport, translator.clone()).default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example"),
        ));
    let service = IngressLayer::new(translator).layer(client);
    let request = HttpRequest::put("/files?key=hidden")
        .extension(
            NativeRoute::new(
                Method::POST,
                http::uri::PathAndQuery::from_static("/v1/files?purpose=attachment"),
            )
            .unwrap(),
        )
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::AUTHORIZATION, "Bearer hidden")
        .body(Full::new(Bytes::from_static(&[0, 255])))
        .expect("native request is valid");
    let response = service.oneshot(request).await.expect("native response");
    assert_eq!(response.status(), StatusCode::CREATED);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "text/plain");
    assert_eq!(
        response
            .into_body()
            .collect()
            .await
            .expect("native response body")
            .to_bytes(),
        "native response"
    );
}

#[test]
fn native_route_requires_an_origin_relative_path() {
    assert!(NativeRoute::new(Method::OPTIONS, http::uri::PathAndQuery::from_static("*")).is_err());
}
