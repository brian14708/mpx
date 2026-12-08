// Integration tests expose no library API.
#![allow(missing_docs)]

use bytes::Bytes;
use http::{Method, Request as HttpRequest, Response as HttpResponse, StatusCode, Uri, header};
use http_body_util::{BodyExt, Full};
use mpx_protocol::{BoxError, Protocol, Translator, prelude::*};
use mpx_tower::transport::{Body, HttpTranslator as _};
use mpx_tower::{IngressLayer, Upstream, UpstreamService};
use tower::{Layer, ServiceExt, service_fn};

#[tokio::test]
async fn interaction_retrieval_preserves_resumed_events_through_transport() {
    const PATH: &str = "/v1beta/interactions/int1?include_input=true&last_event_id=e%2F1&stream=true&feature=%2F&key=hidden";
    const UPSTREAM_PATH: &str =
        "/v1/interactions/int1?include_input=true&last_event_id=e%2F1&stream=true&feature=%2F";
    let resumed = Bytes::from_static(
        b"event: step.delta\ndata: {\"event_type\":\"step.delta\",\"event_id\":\"e2\",\"index\":0,\"delta\":{\"type\":\"text\",\"text\":\"hello\"}}\n\n",
    );
    let expected = resumed.clone();
    let transport = service_fn(move |request: HttpRequest<Body>| {
        let resumed = resumed.clone();
        async move {
            assert_eq!(request.method(), Method::GET);
            assert_eq!(request.uri().host(), Some("gemini.example"));
            assert_eq!(
                request.uri().path_and_query().unwrap().as_str(),
                UPSTREAM_PATH
            );
            assert_eq!(request.headers()[header::ACCEPT], "text/event-stream");
            assert!(!request.headers().contains_key("x-goog-api-key"));
            Ok::<_, BoxError>(
                HttpResponse::builder()
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Full::new(resumed))
                    .expect("upstream response is valid"),
            )
        }
    });
    let translator = Translator::default();
    let client =
        UpstreamService::new(transport, translator.clone()).default_upstream(Upstream::new(
            Protocol::Interactions,
            Uri::from_static("https://gemini.example"),
        ));
    let service = IngressLayer::new(translator.clone()).layer(client);
    let request = HttpRequest::get(PATH)
        .header(header::ACCEPT, "text/event-stream")
        .header("x-goog-api-key", "hidden")
        .body(Bytes::new())
        .expect("resource request is valid");
    let decoded = translator
        .decode_http_request(request.clone())
        .expect("resource is detected");
    let endpoint = decoded.context().unwrap().endpoint().unwrap();
    assert_eq!(endpoint.protocol(), Protocol::Interactions);
    assert!(endpoint.is_native());
    assert!(endpoint.stream());
    assert!(
        translator
            .encode_http_request(&decoded, Protocol::Messages)
            .is_err()
    );
    let encoded = translator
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
    assert_eq!(
        response
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes(),
        expected
    );
}

#[tokio::test]
async fn interaction_cancel_and_delete_preserve_upstream_status_and_body() {
    let translator = Translator::default();
    let transport = service_fn(|request: HttpRequest<Body>| async move {
        let (status, text) = match (request.method(), request.uri().path()) {
            (&Method::DELETE, "/v1/interactions/int1") => (StatusCode::NO_CONTENT, ""),
            (&Method::POST, "/v1/interactions/int1/cancel") => {
                (StatusCode::OK, r#"{"id":"int1","status":"cancelled"}"#)
            }
            other => panic!("unexpected operation {other:?}"),
        };
        Ok::<_, BoxError>(
            HttpResponse::builder()
                .status(status)
                .body(Full::new(Bytes::from_static(text.as_bytes())))
                .expect("upstream response is valid"),
        )
    });
    let client =
        UpstreamService::new(transport, translator.clone()).default_upstream(Upstream::new(
            Protocol::Interactions,
            Uri::from_static("https://gemini.example"),
        ));
    let service = IngressLayer::new(translator).layer(client);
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
        let request = HttpRequest::builder()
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
        assert_eq!(
            response
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes(),
            body
        );
    }
}
