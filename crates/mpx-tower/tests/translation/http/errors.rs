use bytes::Bytes;
use http::{Response as HttpResponse, header};
use mpx_codec::{ClientContext, ModelResponseBody, Transcoder};
use mpx_model::Protocol;
use mpx_tower::transport::HttpTranscoder as _;
use serde_json::Value;

use crate::{body, collect_body};

#[tokio::test]
async fn native_http_error_preserves_status_and_semantics() {
    let transcoder = Transcoder::default();
    let expected = Bytes::from_static(br#"{"error":{"message":"try again","type":"rate_limit_error","code":"slow","param":"model"},"retry_after_ms":300}"#);
    let wire = HttpResponse::builder()
        .status(http::StatusCode::TOO_MANY_REQUESTS)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body(expected.clone()))
        .expect("response is valid");
    let protocol = Protocol::ChatCompletions;
    let decoded = transcoder
        .decode_response(wire, protocol)
        .await
        .expect("error decodes");
    let ModelResponseBody::Error(expected) = decoded.body() else {
        panic!("expected an error")
    };
    let expected = expected.clone();
    let client = ClientContext::new(protocol);
    let response = transcoder
        .encode_response(decoded, &client)
        .await
        .expect("error encodes");
    assert_eq!(response.status(), http::StatusCode::TOO_MANY_REQUESTS);
    let actual = transcoder
        .decode_response(response, protocol)
        .await
        .expect("encoded error decodes");
    let ModelResponseBody::Error(actual) = actual.body() else {
        panic!("expected an encoded error")
    };
    assert_eq!(actual, &expected);
}

#[tokio::test]
async fn translated_errors_keep_request_id_param_and_retry_delay() {
    let transcoder = Transcoder::default();
    let upstream = br#"{"error":{"code":429,"message":"quota","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"12s"}]}}"#;
    let decode = || async {
        let wire = HttpResponse::builder()
            .status(http::StatusCode::TOO_MANY_REQUESTS)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-request-id", "req_9")
            .body(body(Bytes::from_static(upstream)))
            .expect("response is valid");
        transcoder
            .decode_response(wire, Protocol::GenerateContent)
            .await
            .expect("error decodes")
    };
    let decoded = decode().await;
    let ModelResponseBody::Error(error) = decoded.body() else {
        panic!("expected an error");
    };
    assert_eq!(error.kind, mpx_model::ApiErrorKind::RateLimit);
    assert_eq!(error.status, Some(429));
    assert_eq!(error.request_id.as_deref(), Some("req_9"));
    assert_eq!(error.retry_after, Some(std::time::Duration::from_secs(12)));

    let encode = |decoded, protocol| {
        let transcoder = transcoder.clone();
        async move {
            let response = transcoder
                .encode_response(decoded, &ClientContext::new(protocol))
                .await
                .expect("error encodes");
            serde_json::from_slice::<Value>(&collect_body(response.into_body()).await)
                .expect("error is JSON")
        }
    };
    let messages = encode(decoded, Protocol::Messages).await;
    assert_eq!(messages["request_id"], "req_9");
    assert_eq!(messages["error"]["type"], "rate_limit_error");

    let mut decoded = decode().await;
    if let ModelResponseBody::Error(error) = decoded.body_mut() {
        error.param = Some("model".to_owned());
        error.retry_after = Some(std::time::Duration::from_millis(1500));
    }
    let edited = encode(decoded, Protocol::GenerateContent).await;
    assert_eq!(edited["error"]["details"][0]["retryDelay"], "1.500s");
    let mut decoded = decode().await;
    if let ModelResponseBody::Error(error) = decoded.body_mut() {
        error.param = Some("model".to_owned());
    }
    let chat = encode(decoded, Protocol::ChatCompletions).await;
    assert_eq!(chat["error"]["param"], "model");
}
