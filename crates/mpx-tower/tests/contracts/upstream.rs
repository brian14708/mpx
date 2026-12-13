use std::{
    convert::Infallible,
    io,
    task::{Context, Poll, Waker},
};

use bytes::Bytes;
use http::{Request, Response, Uri};
use http_body_util::Full;
use mpx_protocol::{
    ContentBlock, DiagnosticKind, Diagnostics, ModelRequest, ModelResponseBody, Protocol,
    Transcoder,
};
use mpx_tower::{
    BoxError, ClientLayer, ContinuationOrigin, ServiceError, Upstream, UpstreamIdentity,
    UpstreamService,
    transport::{Body, HttpTranscoder as _},
};
use serde_json::json;
use tower::{Layer, Service, ServiceExt, limit::ConcurrencyLimit, service_fn};

use super::collect_json;

#[tokio::test]
async fn upstream_service_rewrites_uri_and_decodes_transport_response() {
    let transport = service_fn(|request: Request<Body>| async move {
        assert_eq!(request.uri(), "https://upstream.example/base/v1/messages");
        Ok::<_, BoxError>(Response::new(Full::new(Bytes::from_static(
            br#"{"id":"msg-1","type":"message","role":"assistant","model":"claude-sonnet-4-8","content":[{"type":"text","text":"pong"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
        ))))
    });
    let client = UpstreamService::new(ConcurrencyLimit::new(transport, 1), Transcoder::default())
        .default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example/base"),
        ));
    let request = Request::new(ModelRequest::builder().model("claude-sonnet-4-8").build());
    let response = client.oneshot(request).await.expect("transport succeeds");
    let diagnostics = response.extensions().get::<Diagnostics>().unwrap();
    assert!(
        diagnostics.entries().iter().any(|entry| {
            entry.kind == DiagnosticKind::Synthesized && entry.path == "max_tokens"
        })
    );
    let mpx_tower::ResponseBody::Model(ModelResponseBody::Complete(response)) =
        response.into_body()
    else {
        panic!("expected complete response");
    };
    assert_eq!(response.content, vec![ContentBlock::text("pong")]);
}

#[tokio::test]
async fn upstream_service_releases_transport_capacity_when_a_request_fails_before_dispatch() {
    let transport = service_fn(|_: Request<Body>| async {
        Ok::<_, BoxError>(Response::new(Full::new(Bytes::new())))
    });
    let mut service =
        UpstreamService::new(ConcurrencyLimit::new(transport, 1), Transcoder::default());
    let mut sibling = service.clone();
    let request = Request::new(ModelRequest::builder().model("claude-sonnet-4-8").build());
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
    let transport = service_fn(|_: Request<Body>| async {
        Err::<Response<Full<Bytes>>, _>(io::Error::from(io::ErrorKind::TimedOut))
    });
    let service =
        UpstreamService::new(transport, Transcoder::default()).default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example"),
        ));
    let request = Request::new(ModelRequest::builder().model("claude-sonnet-4-8").build());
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
async fn upstream_rejects_base_uri_queries_instead_of_dropping_them() {
    let transport = service_fn(|_: Request<Body>| async {
        Ok::<_, BoxError>(Response::new(Full::new(Bytes::new())))
    });
    let service =
        UpstreamService::new(transport, Transcoder::default()).default_upstream(Upstream::new(
            Protocol::Messages,
            Uri::from_static("https://upstream.example/base?key=secret"),
        ));
    let request = Request::new(ModelRequest::builder().model("claude-sonnet-4-8").build());
    let error = service
        .oneshot(request)
        .await
        .expect_err("base query is rejected");
    assert!(
        matches!(error, ServiceError::InvalidUpstreamUri(message) if message.contains("query"))
    );
}

#[tokio::test]
async fn native_continuation_requires_matching_provider_account() {
    for (protocol, path, field, response) in [
        (
            Protocol::Responses,
            "/v1/responses",
            "previous_response_id",
            br#"{"id":"next","model":"m","status":"completed","output":[]}"#.as_slice(),
        ),
        (
            Protocol::Interactions,
            "/v1/interactions",
            "previous_interaction_id",
            br#"{"id":"next","model":"m","status":"completed","steps":[]}"#.as_slice(),
        ),
    ] {
        let transcoder = Transcoder::default();
        let upstream = Upstream::new(protocol, "https://example.test".parse().unwrap());
        let transport = service_fn(move |request: Request<Body>| async move {
            assert_eq!(collect_json(request.into_body()).await[field], "parent");
            Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(response))))
        });
        let client = ClientLayer::new()
            .with_transcoder(transcoder.clone())
            .default_upstream(upstream.clone())
            .layer(transport);
        let decode = || {
            let body = json!({"model":"m","input":"follow-up",(field):"parent"});
            transcoder
                .decode_http_request(
                    Request::post(path)
                        .body(Bytes::from(body.to_string()))
                        .unwrap(),
                )
                .unwrap()
        };
        assert!(client.clone().oneshot(decode()).await.is_err());
        let mut request = decode();
        request.extensions_mut().insert(ContinuationOrigin {
            response_id: "parent".into(),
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
}
