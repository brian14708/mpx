// Integration tests expose no library API.
#![allow(missing_docs)]

use mpx_tower::transport::{Body, HttpTranslator as _};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use bytes::Bytes;
use http::{Request as HttpRequest, Response as HttpResponse, Uri};
use http_body_util::{BodyExt, Full};
use mpx_protocol::{BoxError, ContentBlock, ModelResponseBody, Protocol, StopReason, Translator};
use mpx_tower::{ClientLayer, Upstream};
use serde_json::Value;
use tower::{Layer, ServiceExt, service_fn};

#[tokio::test]
async fn generate_content_continuation_reuses_the_prompt_and_latest_token() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let transport = service_fn({
        let attempts = Arc::clone(&attempts);
        move |request: HttpRequest<Body>| {
            let attempt = attempts.fetch_add(1, Ordering::Relaxed);
            async move {
                assert_eq!(
                    request.uri().path(),
                    "/v1beta/models/gemini:generateContent"
                );
                let bytes = request.into_body().collect().await.unwrap().to_bytes();
                let request: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(
                    request["contents"],
                    serde_json::json!([{"role":"user","parts":[{"text":"go"}]}])
                );
                assert_eq!(request["generationConfig"]["temperature"], 0.5);
                let (text, finish, token) = match attempt {
                    0 => {
                        assert!(request.get("continuationToken").is_none());
                        assert_eq!(request["generationConfig"]["maxOutputTokens"], 100);
                        ("one", "CONTINUATION", Some("first+/="))
                    }
                    1 => {
                        assert_eq!(request["continuationToken"], "first+/=");
                        assert!(request["generationConfig"].get("maxOutputTokens").is_none());
                        (" two", "CONTINUATION", Some("second+/="))
                    }
                    2 => {
                        assert_eq!(request["continuationToken"], "second+/=");
                        (" three", "STOP", None)
                    }
                    _ => panic!("unexpected continuation attempt"),
                };
                let mut candidate = serde_json::json!({
                    "content":{"role":"model","parts":[{"text":text}]},
                    "finishReason":finish
                });
                if let Some(token) = token {
                    candidate["continuationToken"] = serde_json::json!(token);
                }
                let response = serde_json::json!({
                    "candidates":[candidate],
                    "usageMetadata":{"promptTokenCount":2, "candidatesTokenCount":1}
                });
                Ok::<_, BoxError>(HttpResponse::new(Full::new(Bytes::from(
                    response.to_string(),
                ))))
            }
        }
    });
    let translator = Translator::default();
    let client = ClientLayer::new()
        .default_upstream(Upstream::new(
            Protocol::GenerateContent,
            Uri::from_static("https://upstream.example"),
        ))
        .layer(transport);
    let request = translator
        .decode_http_request(
            HttpRequest::post("/v1beta/models/gemini:generateContent")
                .body(Bytes::from_static(br#"{"contents":[{"role":"user","parts":[{"text":"go"}]}],"generationConfig":{"maxOutputTokens":100,"temperature":0.5}}"#))
                .unwrap(),
        )
        .unwrap();
    let response = client.oneshot(request).await.unwrap();
    let ModelResponseBody::Complete(body) = response.into_body() else {
        panic!("expected complete response");
    };
    assert_eq!(attempts.load(Ordering::Relaxed), 3);
    assert_eq!(
        body.content,
        ["one", " two", " three"].map(ContentBlock::text)
    );
    assert_eq!(body.stop_reason.value(), Some(&StopReason::EndTurn));
    assert_eq!(body.usage.output_tokens, Some(3));
}
