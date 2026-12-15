mod errors;
mod sessions;

use bytes::Bytes;
use http::{HeaderName, HeaderValue, Request, Response, StatusCode, header};
use mpx_codec::{ClientContext, Endpoint, Transcoder, WireResponseBody};
use mpx_model::Protocol;
use mpx_tower::transport::HttpTranscoder as _;
use rstest::rstest;
use serde_json::{Value, json};

use crate::{body, collect_body, collect_json, request};

#[test]
fn encoded_requests_strip_credentials_queries_and_hop_by_hop_headers() {
    let transcoder = Transcoder::builder()
        .forward_headers(vec![
            header::AUTHORIZATION,
            HeaderName::from_static("api-key"),
            HeaderName::from_static("x-api-key"),
            HeaderName::from_static("x-goog-api-key"),
            header::COOKIE,
            header::SET_COOKIE,
            header::HOST,
            header::CONTENT_LENGTH,
            HeaderName::from_static("x-trace"),
            header::ACCEPT_ENCODING,
            header::CONTENT_ENCODING,
            header::CONNECTION,
            HeaderName::from_static("x-gateway-secret"),
        ])
        .build();
    let mut raw = request(
        "/v1beta/models/gemini-3-flash-preview:streamGenerateContent?key=secret",
        &json!({"contents":[{"role":"user","parts":[{"text":"hello"}]}]}),
    );
    raw.headers_mut()
        .insert("authorization", HeaderValue::from_static("Bearer secret"));
    raw.headers_mut()
        .insert("api-key", HeaderValue::from_static("azure"));
    raw.headers_mut()
        .insert("x-api-key", HeaderValue::from_static("secret"));
    raw.headers_mut()
        .insert("x-goog-api-key", HeaderValue::from_static("secret"));
    raw.headers_mut()
        .insert("cookie", HeaderValue::from_static("session=secret"));
    raw.headers_mut().insert(
        header::SET_COOKIE,
        HeaderValue::from_static("session=secret"),
    );
    raw.headers_mut()
        .insert(header::HOST, HeaderValue::from_static("gateway.example"));
    raw.headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from_static("999"));
    raw.headers_mut()
        .insert("x-gateway-secret", HeaderValue::from_static("secret"));
    raw.headers_mut()
        .insert(header::ACCEPT_ENCODING, HeaderValue::from_static("gzip"));
    raw.headers_mut().insert(
        header::CONTENT_ENCODING,
        HeaderValue::from_static("identity"),
    );
    raw.headers_mut()
        .insert("connection", HeaderValue::from_static("keep-alive"));
    raw.headers_mut()
        .insert("x-trace", HeaderValue::from_static("t"));
    let decoded = transcoder
        .decode_http_request(raw)
        .expect("request decodes");
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .expect("request encodes");
    assert_eq!(encoded.wire.uri().query(), Some("alt=sse"));
    for name in [
        "authorization",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
        "cookie",
        "set-cookie",
        "host",
        "content-length",
        "connection",
        "accept-encoding",
        "content-encoding",
        "x-gateway-secret",
    ] {
        assert!(encoded.wire.headers().get(name).is_none(), "{name}");
    }
    assert_eq!(encoded.wire.headers()["x-trace"], "t");
}

#[test]
fn forwarding_excludes_connection_fields_and_keeps_encoder_headers() {
    let transcoder = Transcoder::builder()
        .forward_headers(vec![
            HeaderName::from_static("x-trace"),
            HeaderName::from_static("x-session-id"),
            header::ACCEPT,
            header::CONTENT_TYPE,
        ])
        .build();
    let raw = Request::post("/v1/chat/completions")
        .header(header::CONNECTION, "X-Trace, content-type")
        .header(header::CONNECTION, "x-session-id")
        .header(header::CONTENT_TYPE, "text/plain")
        .header(header::ACCEPT, "text/plain")
        .header("x-trace", "only-this-hop")
        .header("x-session-id", "only-this-hop")
        .body(Bytes::from_static(
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .unwrap();
    let decoded = transcoder.decode_http_request(raw).unwrap();
    let wire = transcoder
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap()
        .wire;
    assert_eq!(wire.headers()[header::CONTENT_TYPE], "application/json");
    assert_eq!(wire.headers()[header::ACCEPT], "application/json");
    assert!(!wire.headers().contains_key("x-trace"));
    assert!(!wire.headers().contains_key("x-session-id"));
    assert!(decoded.body().session_id.is_none());
}

const CHAT_RESPONSE: &[u8] = br#"{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;

fn upstream_headers() -> Vec<(&'static str, &'static str)> {
    vec![
        ("x-request-id", "req_1"),
        ("request-id", "req_2"),
        ("anthropic-ratelimit-requests-remaining", "9"),
        ("x-ratelimit-remaining-tokens", "100"),
        ("retry-after-ms", "5"),
        ("set-cookie", "session=secret"),
        ("alt-svc", "h3=\":443\""),
        ("strict-transport-security", "max-age=1"),
        ("access-control-allow-origin", "*"),
        ("www-authenticate", "Bearer"),
        ("server", "upstream"),
        ("via", "1.1 proxy"),
        ("content-length", "999"),
        ("content-encoding", "gzip"),
        ("x-internal", "hidden"),
    ]
}

fn assert_forwarded(headers: &http::HeaderMap, context: &str) {
    for name in [
        "x-request-id",
        "request-id",
        "anthropic-ratelimit-requests-remaining",
        "x-ratelimit-remaining-tokens",
        "retry-after-ms",
    ] {
        assert!(headers.contains_key(name), "{context}: {name} is forwarded");
    }
    for name in [
        "set-cookie",
        "alt-svc",
        "strict-transport-security",
        "access-control-allow-origin",
        "www-authenticate",
        "server",
        "via",
        "content-length",
        "content-encoding",
        "x-internal",
    ] {
        assert!(!headers.contains_key(name), "{context}: {name} is withheld");
    }
}

const CHAT_STREAM_RESPONSE: &[u8] = b"data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
const RATE_LIMIT_RESPONSE: &[u8] =
    br#"{"error":{"message":"slow down","type":"rate_limit_error"}}"#;

#[rstest]
#[case::buffered_json(CHAT_RESPONSE, "application/json", StatusCode::OK, false)]
#[case::synthesized_stream(CHAT_RESPONSE, "application/json", StatusCode::OK, true)]
#[case::sse_stream(CHAT_STREAM_RESPONSE, "text/event-stream", StatusCode::OK, true)]
#[case::error_json(
    RATE_LIMIT_RESPONSE,
    "application/json",
    StatusCode::TOO_MANY_REQUESTS,
    false
)]
#[tokio::test]
async fn model_responses_share_one_header_allowlist(
    #[case] payload: &'static [u8],
    #[case] content_type: &str,
    #[case] status: StatusCode,
    #[case] stream: bool,
    #[values(Protocol::ChatCompletions, Protocol::Messages, Protocol::Responses)]
    client_protocol: Protocol,
) {
    let transcoder = Transcoder::default();
    let mut upstream = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::ETAG, "\"upstream\"")
        .header(header::CONNECTION, "X-RateLimit-Limit-Tokens")
        .header("x-ratelimit-limit-tokens", "200");
    for (name, value) in upstream_headers() {
        upstream = upstream.header(name, value);
    }
    let upstream = upstream.body(body(Bytes::from_static(payload))).unwrap();
    let decoded = transcoder
        .decode_response(upstream, Protocol::ChatCompletions)
        .await
        .unwrap();
    let client = ClientContext::new(Endpoint::from(client_protocol).with_stream(stream));
    let encoded = transcoder.encode_response(decoded, &client).await.unwrap();
    let context = format!("{client_protocol} {status} stream={stream}");
    assert_forwarded(encoded.headers(), &context);
    for withheld in ["x-ratelimit-limit-tokens", "etag", "connection"] {
        assert!(
            !encoded.headers().contains_key(withheld),
            "{context}: {withheld}"
        );
    }
    assert_eq!(
        encoded.headers()[header::CONTENT_TYPE],
        if stream {
            "text/event-stream"
        } else {
            "application/json"
        },
        "{context}"
    );
    if stream && client_protocol == Protocol::Responses {
        let bytes = collect_body(encoded.into_body()).await;
        assert!(
            std::str::from_utf8(&bytes)
                .expect("SSE is UTF-8")
                .contains("response.completed")
        );
    }
}

#[tokio::test]
async fn provider_text_error_survives_http_and_json_encoding() {
    const MESSAGE: &str = "upstream unavailable\n";
    let transcoder = Transcoder::default();
    let protocol = Protocol::ChatCompletions;
    let client = ClientContext::new(protocol);
    let upstream = || {
        Response::builder()
            .status(StatusCode::BAD_GATEWAY)
            .header(header::CONTENT_TYPE, "text/plain")
            .body(body(Bytes::from_static(MESSAGE.as_bytes())))
            .unwrap()
    };

    let decoded = transcoder
        .decode_response(upstream(), protocol)
        .await
        .unwrap();
    let http = transcoder.encode_response(decoded, &client).await.unwrap();
    assert_eq!(http.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(http.headers()[header::CONTENT_TYPE], "application/json");
    let http = collect_json(http.into_body()).await;
    assert_eq!(http["error"]["message"], MESSAGE);

    let decoded = transcoder
        .decode_response(upstream(), protocol)
        .await
        .unwrap();
    let json = transcoder.encode_reply(decoded, &client).unwrap();
    assert_eq!(json.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(json.headers()[header::CONTENT_TYPE], "application/json");
    let WireResponseBody::Json(raw) = json.into_body() else {
        panic!("expected a JSON error");
    };
    let json: Value = serde_json::from_str(raw.get()).unwrap();
    assert_eq!(json["error"]["message"], MESSAGE);
}

#[tokio::test]
async fn passthrough_responses_withhold_the_never_list() {
    let transcoder = Transcoder::default();
    let mut upstream = Response::builder().header(header::CONTENT_TYPE, "application/octet-stream");
    for (name, value) in upstream_headers() {
        upstream = upstream.header(name, value);
    }
    let upstream = upstream.body(body(Bytes::from_static(b"raw"))).unwrap();
    let request = Request::get("/v1/files").body(Bytes::new()).unwrap();
    let prepared = transcoder
        .translate_http_request(request, Protocol::Messages)
        .unwrap();
    let encoded = mpx_tower::transport::HttpReply::translate(&prepared.reply, upstream)
        .await
        .unwrap();
    let headers = encoded.headers();
    for name in ["x-request-id", "x-internal", "content-encoding"] {
        assert!(headers.contains_key(name), "{name} passes through");
    }
    for name in [
        "set-cookie",
        "alt-svc",
        "strict-transport-security",
        "access-control-allow-origin",
        "www-authenticate",
        "server",
        "via",
    ] {
        assert!(!headers.contains_key(name), "{name} is withheld");
    }
}

#[test]
fn passthrough_requests_drop_credentials_and_client_identity() {
    let transcoder = Transcoder::default();
    let mut raw = Request::post("/v1/files/upload?key=secret&alt=sse&%6Bey=also")
        .body(Bytes::from_static(b"{}"))
        .unwrap();
    for (name, value) in [
        ("authorization", "Bearer client"),
        ("api-key", "azure"),
        ("x-api-key", "anthropic"),
        ("x-goog-api-key", "gemini"),
        ("cookie", "c=1"),
        ("proxy-authorization", "p"),
        ("x-forwarded-for", "10.0.0.1"),
        ("forwarded", "for=10.0.0.1"),
        ("x-real-ip", "10.0.0.1"),
        ("cf-connecting-ip", "10.0.0.1"),
        ("origin", "https://site.example"),
        ("referer", "https://site.example/page"),
        ("accept-encoding", "gzip"),
        ("content-encoding", "gzip"),
        ("connection", "x-hop"),
        ("x-hop", "remove"),
        ("x-custom", "kept"),
    ] {
        raw.headers_mut()
            .insert(name, HeaderValue::from_static(value));
    }
    let decoded = transcoder.decode_http_request(raw).unwrap();
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(
        encoded.wire.uri().path_and_query().unwrap().as_str(),
        "/v1/files/upload?alt=sse"
    );
    let headers = encoded.wire.headers();
    assert_eq!(headers["x-custom"], "kept");
    assert_eq!(headers[header::ACCEPT_ENCODING], "gzip");
    assert_eq!(headers[header::CONTENT_ENCODING], "gzip");
    for name in [
        "authorization",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
        "cookie",
        "proxy-authorization",
        "x-forwarded-for",
        "forwarded",
        "x-real-ip",
        "cf-connecting-ip",
        "origin",
        "referer",
        "connection",
        "x-hop",
    ] {
        assert!(!headers.contains_key(name), "{name} is dropped");
    }
}
