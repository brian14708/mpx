use std::convert::Infallible;

use bytes::Bytes;
use http::{Request, Response, StatusCode};
use http_body_util::Full;
use mpx_protocol::{Body, ModelCatalog, Protocol, Translator, prelude::*};
use mpx_tower::{Client, ClientLayer, Ingress, IngressLayer, Upstream};
use serde_json::json;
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
async fn anthropic_token_counting_dispatches_a_native_count_request() {
    let translator = Translator::default();
    let transport = service_fn(|request: Request<Body>| async move {
        assert_eq!(request.uri().path(), "/v1/messages/count_tokens");
        Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(
            br#"{"input_tokens":17}"#,
        ))))
    });
    let ingress = IngressLayer::new(translator.clone()).layer(
        ClientLayer::new()
            .with_translator(translator)
            .default_upstream(Upstream::new(
                Protocol::Messages,
                "https://example.test".parse().unwrap(),
            ))
            .layer(transport),
    );
    let response = ingress
        .oneshot(post_json(
            "/v1/messages/count_tokens",
            &json!({
                "model":"m","messages":[{"role":"user","content":"hello"}]
            }),
        ))
        .await
        .unwrap();
    assert_eq!(
        collect_json(response.into_body()).await,
        json!({"input_tokens":17})
    );
}

#[tokio::test]
async fn responses_compaction_requires_a_responses_upstream() {
    let transport = service_fn(|request: Request<Body>| async move {
        assert_eq!(request.uri().path(), "/v1/responses/compact");
        assert_eq!(collect_json(request.into_body()).await["model"], "m");
        Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(
            br#"{"object":"response.compaction","output":[]}"#,
        ))))
    });
    let translator = Translator::default();
    let upstream = |protocol| Upstream::new(protocol, "https://example.test".parse().unwrap());
    let service = |protocol| {
        IngressLayer::new(translator.clone()).layer(
            ClientLayer::new()
                .with_translator(translator.clone())
                .default_upstream(upstream(protocol))
                .layer(transport),
        )
    };
    let request = || {
        post_json(
            "/v1/responses/compact",
            &json!({"model":"m","input":"hello"}),
        )
    };
    let response = service(Protocol::Responses)
        .oneshot(request())
        .await
        .unwrap();
    assert_eq!(
        collect_json(response.into_body()).await["object"],
        "response.compaction"
    );
    let response = service(Protocol::ChatCompletions)
        .oneshot(request())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

fn model_ingress<T>(transport: T, protocol: Protocol) -> Ingress<Client<T>> {
    let translator = Translator::builder()
        .token_count_policy(mpx_protocol::TokenCountPolicy::AllowEstimate)
        .build();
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

#[tokio::test]
async fn anthropic_token_counting_estimates_for_a_chat_upstream() {
    let transport = service_fn(
        async |_: Request<Body>| -> Result<Response<Full<Bytes>>, Infallible> {
            panic!("token counting must not dispatch to a Chat upstream");
        },
    );
    let response = model_ingress(transport, Protocol::ChatCompletions)
        .oneshot(post_json(
            "/v1/messages/count_tokens",
            &json!({"model":"m","messages":[{"role":"user","content":"hello there, how are you?"}]}),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = collect_json(response.into_body()).await;
    let count = body["input_tokens"].as_u64().expect("estimate is a count");
    assert!(count > 0 && count < 100, "{body}");
    assert_eq!(body.as_object().unwrap().len(), 1);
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
        .token_count_policy(mpx_protocol::TokenCountPolicy::AllowEstimate)
        .build();
    let target = Upstream::new(
        Protocol::ChatCompletions,
        "https://example.test".parse().unwrap(),
    );
    for (translator, capabilities) in [
        (strict, None),
        (opted_in, Some(mpx_protocol::RouteCapabilities::default())),
    ] {
        let ingress = IngressLayer::new(translator.clone()).layer(
            ClientLayer::new()
                .with_translator(translator)
                .default_upstream(target.clone())
                .layer(transport),
        );
        let mut request = post_json(
            "/v1/messages/count_tokens",
            &json!({"model":"m","messages":[{"role":"user","content":"hello"}]}),
        );
        request.context_mut().set_route_capabilities(capabilities);
        let response = ingress.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn gemini_count_tokens_forwards_to_a_gemini_upstream() {
    let transport = service_fn(|request: Request<Body>| async move {
        assert_eq!(
            request.uri().path(),
            "/v1beta/models/gemini-pro:countTokens"
        );
        Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(
            br#"{"totalTokens":9}"#,
        ))))
    });
    let response = model_ingress(transport, Protocol::GenerateContent)
        .oneshot(post_json(
            "/v1beta/models/gemini-pro:countTokens",
            &json!({"contents":[{"role":"user","parts":[{"text":"hello"}]}]}),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        collect_json(response.into_body()).await,
        json!({"totalTokens":9})
    );
}

#[tokio::test]
async fn gemini_count_tokens_estimates_for_a_chat_upstream() {
    let transport = service_fn(
        async |_: Request<Body>| -> Result<Response<Full<Bytes>>, Infallible> {
            panic!("token counting must not dispatch to a Chat upstream");
        },
    );
    let response = model_ingress(transport, Protocol::ChatCompletions)
        .oneshot(post_json(
            "/v1beta/models/gemini-pro:countTokens",
            &json!({"contents":[{"role":"user","parts":[{"text":"hello"}]}]}),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = collect_json(response.into_body()).await;
    assert!(
        body["totalTokens"].as_u64().is_some_and(|count| count > 0),
        "{body}"
    );
}
