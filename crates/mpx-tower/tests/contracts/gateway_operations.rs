use std::convert::Infallible;

use bytes::Bytes;
use http::{Request, Response, StatusCode};
use http_body_util::Full;
use mpx_codec::{ModelCatalog, RequestExt as _, TokenCountPolicy, Transcoder};
use mpx_model::Protocol;
use mpx_tower::{IngressLayer, transport::Body};
use serde_json::{Value, json};
use tower::{Layer, ServiceExt, service_fn};

use super::{collect_json, model_ingress, post_json, unexpected_dispatch};

#[tokio::test]
async fn model_discovery_returns_the_authorized_catalog() {
    let ingress = IngressLayer::new(Transcoder::default()).layer(service_fn(
        async |_: Request<mpx_model::ModelRequest>| -> Result<Response<mpx_tower::ResponseBody>, Infallible> {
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
async fn discovery_validates_common_session_headers_before_serving_the_catalog() {
    for path in ["/v1/models", "/v1/models/visible", "/v1beta/models"] {
        for (affinity, expected) in [
            ("shared", StatusCode::OK),
            ("other", StatusCode::BAD_REQUEST),
        ] {
            let mut request = Request::get(path)
                .header("session-id", "provider-only")
                .header("x-session-id", "shared")
                .header("x-session-affinity", affinity)
                .body(Full::new(Bytes::new()))
                .unwrap();
            request
                .extensions_mut()
                .insert(ModelCatalog(vec![json!({"id":"visible"})]));
            let response = model_ingress(
                Transcoder::default(),
                service_fn(unexpected_dispatch),
                Protocol::Responses,
            )
            .oneshot(request)
            .await
            .unwrap();
            assert_eq!(response.status(), expected, "{path}");
            if expected == StatusCode::BAD_REQUEST {
                let body = collect_json(response.into_body()).await;
                assert!(
                    body["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("conflicting session identifiers")
                );
            }
        }
    }
}

#[tokio::test]
async fn responses_compaction_paths_dispatch_buffered_generation() {
    let reply = json!({
        "id":"resp_compact", "object":"response.compaction", "created_at":123,
        "output":[
            {"id":"msg_1", "type":"message", "role":"user", "status":"completed",
             "content":[{"type":"input_text", "text":"hello"}]},
            {"id":"cmp_1", "type":"compaction", "encrypted_content":"opaque"}
        ],
        "usage":{"input_tokens":12,"output_tokens":4,"total_tokens":16,
                 "input_tokens_details":{"cached_tokens":3},
                 "output_tokens_details":{"reasoning_tokens":2}}
    });
    let wire_reply = Bytes::from(reply.to_string());
    for path in ["/v1/responses/compact", "/responses/compact"] {
        let wire_reply = wire_reply.clone();
        let transport = service_fn(move |request: Request<Body>| {
            let wire_reply = wire_reply.clone();
            async move {
                assert_eq!(request.uri().path(), "/v1/responses/compact");
                assert_eq!(request.headers()[http::header::ACCEPT], "application/json");
                let body = collect_json(request.into_body()).await;
                assert_eq!(body["model"], "m");
                assert_eq!(body["instructions"], "Preserve decisions.");
                assert_eq!(body["image"]["context_compression"], "enabled");
                assert_eq!(body["input"][0]["content"][0]["text"], "hello");
                assert!(body.get("stream").is_none());
                assert!(body.get("metadata").is_none());
                Ok::<_, Infallible>(Response::new(Full::new(wire_reply)))
            }
        });
        let mut request = post_json(
            path,
            &json!({"model":"m","input":"hello",
            "instructions":"Preserve decisions.","image":{"context_compression":"enabled"}}),
        );
        request
            .headers_mut()
            .insert("session_id", "session-1".parse().unwrap());
        let response = model_ingress(Transcoder::default(), transport, Protocol::Responses)
            .oneshot(request)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(collect_json(response.into_body()).await, reply);
    }
}

#[tokio::test]
async fn responses_compaction_requires_a_responses_upstream() {
    let response = model_ingress(
        Transcoder::default(),
        service_fn(unexpected_dispatch),
        Protocol::ChatCompletions,
    )
    .oneshot(post_json(
        "/v1/responses/compact",
        &json!({"model":"m","input":"hello"}),
    ))
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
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
        let response = model_ingress(Transcoder::default(), transport, protocol)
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
    let transport = service_fn(unexpected_dispatch);
    let transcoder = Transcoder::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
        .build();
    for (_, path, input, count_key) in token_count_requests() {
        let response = model_ingress(transcoder.clone(), transport, Protocol::ChatCompletions)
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
    let transport = service_fn(unexpected_dispatch);
    let strict = Transcoder::default();
    let opted_in = Transcoder::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
        .build();
    for (transcoder, capabilities) in [
        (strict, None),
        (
            opted_in,
            Some(mpx_model::capability::RouteCapabilities::default()),
        ),
    ] {
        let ingress = model_ingress(transcoder, transport, Protocol::ChatCompletions);
        let mut request = post_json(
            "/v1/messages/count_tokens",
            &json!({"model":"m","messages":[{"role":"user","content":"hello"}]}),
        );
        request.context_mut().set_route_capabilities(capabilities);
        let response = ingress.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
