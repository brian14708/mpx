use mpx_tower::transport::Body;
use std::convert::Infallible;

use bytes::Bytes;
use http::{Request, Response, StatusCode};
use http_body_util::Full;
use mpx_protocol::{ModelCatalog, Protocol, TokenCountPolicy, Translator, prelude::*};
use mpx_tower::{Client, ClientLayer, Ingress, IngressLayer, Upstream};
use serde_json::{Value, json};
use tower::{Layer, ServiceExt, service_fn};

use super::{collect_json, post_json};

#[tokio::test]
async fn model_discovery_returns_the_authorized_catalog() {
    let ingress = IngressLayer::new(Translator::default()).layer(service_fn(
        async |_: Request<mpx_protocol::ModelRequest>| -> Result<Response<mpx_protocol::ModelResponseBody>, Infallible> {
            panic!("model discovery must not call the upstream service");
        },
    ));
    let mut catalog = Request::get("/v1/models")
        .body(Full::new(Bytes::new()))
        .unwrap();
    catalog
        .extensions_mut()
        .insert(ModelCatalog(vec![json!({"id":"visible","object":"model"})]));
    let response = ingress.oneshot(catalog).await.unwrap();
    assert_eq!(
        collect_json(response.into_body()).await["data"][0]["id"],
        "visible"
    );
}

#[tokio::test]
async fn responses_compaction_paths_are_regular_passthrough() {
    for path in ["/v1/responses/compact", "/responses/compact"] {
        let transport = service_fn(move |request: Request<Body>| async move {
            assert_eq!(request.uri().path(), path);
            assert_eq!(collect_json(request.into_body()).await["model"], "m");
            Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(b"upstream"))))
        });
        let response = model_ingress(Translator::default(), transport, Protocol::ChatCompletions)
            .oneshot(post_json(path, &json!({"model":"m","input":"hello"})))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }
}

fn model_ingress<T>(
    translator: Translator,
    transport: T,
    protocol: Protocol,
) -> Ingress<Client<T>> {
    IngressLayer::new(translator.clone()).layer(
        ClientLayer::new()
            .with_translator(translator)
            .default_upstream(Upstream::new(
                protocol,
                "https://example.test".parse().unwrap(),
            ))
            .layer(transport),
    )
}

fn token_count_requests() -> [(Protocol, &'static str, Value, &'static str); 2] {
    [
        (
            Protocol::Messages,
            "/v1/messages/count_tokens",
            json!({"model":"claude-sonnet-4-8","messages":[{"role":"user","content":"hello there, how are you?"}]}),
            "input_tokens",
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/gemini-3-pro-preview:countTokens",
            json!({"contents":[{"role":"user","parts":[{"text":"hello"}]}]}),
            "totalTokens",
        ),
    ]
}

#[tokio::test]
async fn token_counting_dispatches_to_native_upstreams() {
    for (protocol, path, input, count_key) in token_count_requests() {
        let transport = service_fn(move |request: Request<Body>| async move {
            assert_eq!(request.uri().path(), path);
            Ok::<_, Infallible>(Response::new(Full::new(Bytes::from(
                json!({count_key: 17}).to_string(),
            ))))
        });
        let response = model_ingress(Translator::default(), transport, protocol)
            .oneshot(post_json(path, &input))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        assert_eq!(
            collect_json(response.into_body()).await,
            json!({count_key: 17}),
            "{path}"
        );
    }
}

#[tokio::test]
async fn token_counting_estimates_for_a_chat_upstream() {
    let transport = service_fn(
        async |_: Request<Body>| -> Result<Response<Full<Bytes>>, Infallible> {
            panic!("token counting must not dispatch to a Chat upstream");
        },
    );
    let translator = Translator::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
        .build();
    for (_, path, input, count_key) in token_count_requests() {
        let response = model_ingress(translator.clone(), transport, Protocol::ChatCompletions)
            .oneshot(post_json(path, &input))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        let body = collect_json(response.into_body()).await;
        assert!(
            body[count_key]
                .as_u64()
                .is_some_and(|count| (1..100).contains(&count)),
            "{path}: {body}"
        );
        assert_eq!(body.as_object().unwrap().len(), 1, "{path}");
    }
}

#[tokio::test]
async fn chat_token_counting_needs_both_estimate_policy_and_route_support() {
    let transport = service_fn(
        async |_: Request<Body>| -> Result<Response<Full<Bytes>>, Infallible> {
            panic!("a rejected count must never dispatch");
        },
    );
    let strict = Translator::default();
    let opted_in = Translator::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
        .build();
    for (translator, capabilities) in [
        (strict, None),
        (opted_in, Some(mpx_protocol::RouteCapabilities::default())),
    ] {
        let ingress = model_ingress(translator, transport, Protocol::ChatCompletions);
        let mut request = post_json(
            "/v1/messages/count_tokens",
            &json!({"model":"m","messages":[{"role":"user","content":"hello"}]}),
        );
        request.context_mut().set_route_capabilities(capabilities);
        let response = ingress.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
