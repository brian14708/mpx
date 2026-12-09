use mpx_protocol::RequestExt as _;
use mpx_tower::transport::HttpTranslator as _;

use bytes::Bytes;
use http::{HeaderName, HeaderValue, Request, Response, StatusCode, header};
use mpx_protocol::{ClientContext, Endpoint, Error, GenerationBody, Protocol, Translator};
use serde_json::{Value, json};

use super::{body, collect_body, request};

#[tokio::test]
async fn session_id_is_decoded_from_the_header() {
    let translator = Translator::default();
    let input = json!({"model":"gpt-5.6-sol","input":"hello"});
    let raw = || request("/v1/responses", &input);
    let mut with_session = raw();
    with_session
        .headers_mut()
        .insert("X-Session-Id", HeaderValue::from_static("session-123"));

    let decoded = translator
        .decode_http_request(with_session)
        .expect("request decodes");
    assert_eq!(decoded.body().session_id.as_deref(), Some("session-123"));
    let normalized = serde_json::to_value(decoded.body()).expect("model request serializes");
    assert_eq!(normalized["session_id"], "session-123");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Responses)
        .expect("request encodes");
    assert!(!encoded.wire.headers().contains_key("x-session-id"));
    let encoded: Value =
        serde_json::from_slice(&encoded.wire.into_body()).expect("request body is JSON");
    assert_eq!(encoded["metadata"]["session_id"], "session-123");
    assert_eq!(encoded["input"][0]["content"][0]["text"], "hello");

    let decoded = translator
        .decode_http_request(raw())
        .expect("request decodes");
    assert!(decoded.body().session_id.is_none());
    let normalized = serde_json::to_value(decoded.body()).expect("model request serializes");
    assert!(normalized.get("session_id").is_none());

    for value in [b"".as_slice(), b"   ".as_slice(), b"\xff".as_slice()] {
        let mut with_unusable_session = raw();
        with_unusable_session.headers_mut().insert(
            "x-session-id",
            HeaderValue::from_bytes(value).expect("valid HTTP header value"),
        );
        let decoded = translator
            .decode_http_request(with_unusable_session)
            .expect("request decodes");
        assert!(decoded.body().session_id.is_none());
    }
}

#[test]
fn session_id_is_decoded_from_native_headers() {
    let translator = Translator::default();
    for (path, input, names) in [
        (
            "/v1/responses",
            json!({"model":"m","input":"hello"}),
            ["session_id", "session-id"].as_slice(),
        ),
        (
            "/v1/messages",
            json!({"model":"m","max_tokens":8,"messages":[]}),
            ["x-claude-code-session-id", "claude-code-session-id"].as_slice(),
        ),
        (
            "/v1/chat/completions",
            json!({"model":"m","messages":[]}),
            ["x-session-affinity", "x-deepseek-harness-session-id"].as_slice(),
        ),
    ] {
        for &name in names {
            let mut raw = request(path, &input);
            raw.headers_mut()
                .insert("x-session-id", HeaderValue::from_static(" "));
            raw.headers_mut()
                .insert(name, HeaderValue::from_static(" native-id "));
            let decoded = translator
                .decode_http_request(raw.clone())
                .expect("request decodes");
            assert_eq!(
                decoded.body().session_id.as_deref(),
                Some("native-id"),
                "{name}"
            );

            raw.headers_mut()
                .append("x-session-id", HeaderValue::from_static("explicit-id"));
            assert!(translator.decode_http_request(raw).is_err(), "{name}");
        }
    }
}

#[tokio::test]
async fn session_id_is_decoded_from_native_body_context() {
    let translator = Translator::default();
    let mut responses = request(
        "/v1/responses",
        &json!({"model":"m","input":"hello","client_metadata":{"session_id":"codex"}}),
    );
    responses
        .headers_mut()
        .insert("session-id", HeaderValue::from_static("codex"));
    responses
        .headers_mut()
        .insert("thread-id", HeaderValue::from_static("codex-thread"));
    let decoded = translator
        .decode_http_request(responses.clone())
        .expect("request decodes");
    assert_eq!(decoded.body().session_id.as_deref(), Some("codex"));
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Responses)
        .expect("request encodes");
    let actual = translator
        .decode_http_request(encoded.wire)
        .expect("encoded request decodes");
    assert_eq!(actual.body(), decoded.body());

    for (metadata, expected) in [
        (
            json!({"session_id":"direct","user_id":"user_device_session_direct"}),
            Some("direct"),
        ),
        (
            json!({"user_id":r#"{"session_id":"current","device_id":"device"}"#}),
            Some("current"),
        ),
        (
            json!({"user_id":"user_device_account__session_legacy"}),
            None,
        ),
        (
            json!({"user_id":r#"{"session_id":false,"device_id":"user_device_session_bad"}"#}),
            None,
        ),
        (json!({"user_id":"customer-123"}), None),
    ] {
        let raw = request(
            "/v1/messages",
            &json!({"model":"m","max_tokens":8,"messages":[],"metadata":metadata}),
        );
        let decoded = translator
            .decode_http_request(raw)
            .expect("request decodes");
        assert_eq!(decoded.body().session_id.as_deref(), expected);
        let encoded = translator
            .encode_http_request(&decoded, Protocol::Messages)
            .expect("request encodes");
        let actual = translator
            .decode_http_request(encoded.wire)
            .expect("encoded request decodes");
        assert_eq!(actual.body(), decoded.body());
    }
}

#[test]
fn session_sources_are_reconciled_and_forwarded() {
    let translator = Translator::builder()
        .forward_headers(vec![HeaderName::from_static("x-session-id")])
        .build();
    let responses = |extra| session_request(Protocol::Responses, extra);
    let messages = |extra| session_request(Protocol::Messages, extra);
    let chat = |extra| session_request(Protocol::ChatCompletions, extra);
    let gemini = |extra| session_request(Protocol::GenerateContent, extra);
    let cases: [(_, &[(&str, &str)], _); 17] = [
        (
            responses(&json!({"client_metadata": {"session_id": "a"}})),
            &[],
            Some("a"),
        ),
        (responses(&json!({"session_id": "  a  "})), &[], Some("a")),
        (responses(&json!({"session_id": "  "})), &[], None),
        (responses(&json!({"session_id": 7})), &[], None),
        (
            responses(&json!({"metadata": {"session_id": "a"}, "session_id": "a"})),
            &[],
            Some("a"),
        ),
        (
            responses(&json!({"session_id": "a"})),
            &[("thread-id", "t")],
            Some("a"),
        ),
        (responses(&json!({})), &[("thread-id", "t")], Some("t")),
        (
            responses(&json!({})),
            &[("x-claude-code-session-id", "c")],
            None,
        ),
        (
            responses(&json!({"metadata": {"session_id": "x"}})),
            &[("x-session-id", "x"), ("x-session-affinity", "x")],
            Some("x"),
        ),
        (
            messages(&json!({"metadata": {"user_id": {"session_id": "s1"}}})),
            &[],
            Some("s1"),
        ),
        (
            messages(&json!({"metadata": {"user_id": {"session_id": "s1"}}})),
            &[("claude-code-session-id", "s1")],
            Some("s1"),
        ),
        (messages(&json!({})), &[("session_id", "other")], None),
        (messages(&json!({})), &[("thread-id", "other")], None),
        (
            chat(&json!({"metadata": {"session_id": "c"}})),
            &[("session-id", "c")],
            Some("c"),
        ),
        (
            chat(&json!({"session_id": "top"})),
            &[("thread-id", "t")],
            None,
        ),
        (
            gemini(&json!({"labels": {"session_id": "g"}})),
            &[("x-session-id", "g")],
            Some("g"),
        ),
        (
            gemini(&json!({"labels": {"session_id": "h"}})),
            &[("session_id", "g")],
            Some("h"),
        ),
    ];
    for (mut raw, headers, expected) in cases {
        for &(name, value) in headers {
            raw.headers_mut()
                .append(name, HeaderValue::from_static(value));
        }
        let path = raw.uri().clone();
        let decoded = translator.decode_http_request(raw).unwrap();
        assert_eq!(
            decoded.body().session_id.as_deref(),
            expected,
            "{path} {headers:?}"
        );
        let client = decoded.context().unwrap().endpoint().unwrap().protocol();
        for upstream in [client, Protocol::ChatCompletions, Protocol::Messages] {
            let wire = translator
                .encode_http_request(&decoded, upstream)
                .unwrap()
                .wire;
            let forwarded = wire
                .headers()
                .get("x-session-id")
                .map(|value| value.to_str().unwrap());
            assert_eq!(forwarded, expected, "{path} {headers:?}");
        }
    }
}

#[test]
fn conflicting_session_sources_are_rejected() {
    let translator = Translator::default();
    let responses = |extra| session_request(Protocol::Responses, extra);
    let messages = |extra| session_request(Protocol::Messages, extra);
    let chat = |extra| session_request(Protocol::ChatCompletions, extra);
    let cases: [(_, &[(&str, &str)], _); 10] = [
        (
            responses(
                &json!({"client_metadata": {"session_id": "b"}, "metadata": {"session_id": "a"}}),
            ),
            &[],
            Protocol::Responses,
        ),
        (
            responses(&json!({"metadata": {"session_id": "a"}, "session_id": "b"})),
            &[],
            Protocol::Responses,
        ),
        (
            responses(&json!({"client_metadata": {"session_id": "a"}, "session_id": "b"})),
            &[],
            Protocol::Responses,
        ),
        (
            responses(&json!({"session_id": "a"})),
            &[("session_id", "b")],
            Protocol::Responses,
        ),
        (
            responses(&json!({})),
            &[("session-id", "a"), ("session_id", "b")],
            Protocol::Responses,
        ),
        (
            responses(&json!({})),
            &[("thread-id", "a"), ("thread-id", "b")],
            Protocol::Responses,
        ),
        (
            responses(&json!({"metadata": {"session_id": "x"}})),
            &[("x-deepseek-harness-session-id", "d")],
            Protocol::Responses,
        ),
        (
            messages(&json!({"metadata": {"session_id": "s0", "user_id": {"session_id": "s1"}}})),
            &[],
            Protocol::Messages,
        ),
        (
            messages(&json!({"metadata": {"user_id": {"session_id": "s1"}}})),
            &[("x-claude-code-session-id", "s2")],
            Protocol::Messages,
        ),
        (
            chat(&json!({"metadata": {"session_id": "c"}})),
            &[("session-id", "d")],
            Protocol::ChatCompletions,
        ),
    ];
    for (mut raw, headers, expected_protocol) in cases {
        for &(name, value) in headers {
            raw.headers_mut()
                .append(name, HeaderValue::from_static(value));
        }
        let result = translator.decode_http_request(raw);
        assert!(
            matches!(
                &result,
                Err(Error::InvalidRequest { protocol, message })
                    if protocol == &expected_protocol && message == "conflicting session identifiers"
            ),
            "{result:?}"
        );
    }
}

fn session_request(protocol: Protocol, fields: &Value) -> Request<Bytes> {
    let (path, mut body) = match protocol {
        Protocol::Responses => ("/v1/responses", json!({"model": "m", "input": "hi"})),
        Protocol::Messages => (
            "/v1/messages",
            json!({
                "model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}],
            }),
        ),
        Protocol::ChatCompletions => (
            "/v1/chat/completions",
            json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
            }),
        ),
        Protocol::GenerateContent => (
            "/v1beta/models/g:generateContent",
            json!({
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            }),
        ),
        _ => unreachable!("unsupported session test protocol"),
    };
    body.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    request(path, &body)
}

#[tokio::test]
async fn session_ids_round_trip_through_provider_bodies() {
    let translator = Translator::default();
    for (protocol, path, pointer, input) in [
        (
            Protocol::ChatCompletions,
            "/v1/chat/completions",
            "/metadata",
            json!({"model":"m","messages":[],"metadata":{"session_id":"wire-id","other":"keep"}}),
        ),
        (
            Protocol::Responses,
            "/v1/responses",
            "/metadata",
            json!({"model":"m","input":"hello","metadata":{"session_id":"wire-id","other":"keep"}}),
        ),
        (
            Protocol::GenerateContent,
            "/v1beta/models/gemini-3-flash-preview:generateContent",
            "/labels",
            json!({"labels":{"session_id":"wire-id","other":"keep"}}),
        ),
        (
            Protocol::Interactions,
            "/v1beta/interactions",
            "/webhook_config/user_metadata",
            json!({"model":"m","input":"hello","webhook_config":{"user_metadata":{"session_id":"wire-id","other":"keep"}}}),
        ),
    ] {
        let raw = || request(path, &input);
        let decoded = translator
            .decode_http_request(raw())
            .expect("request decodes");
        assert_eq!(decoded.body().session_id.as_deref(), Some("wire-id"));
        let unchanged = translator
            .encode_http_request(&decoded, protocol)
            .expect("request encodes");
        let actual = translator
            .decode_http_request(unchanged.wire)
            .expect("encoded request decodes");
        assert_eq!(actual.body(), decoded.body());

        let mut with_header = raw();
        with_header
            .headers_mut()
            .insert("x-session-id", HeaderValue::from_static("header-id"));
        assert!(translator.decode_http_request(with_header.clone()).is_err());
        with_header
            .headers_mut()
            .insert("x-session-id", HeaderValue::from_static("wire-id"));
        let mut decoded = translator
            .decode_http_request(with_header)
            .expect("matching session IDs");
        decoded.body_mut().session_id = Some("header-id".to_owned());

        let encoded = translator
            .encode_http_request(&decoded, protocol)
            .expect("request encodes");
        let encoded: Value =
            serde_json::from_slice(&encoded.wire.into_body()).expect("request body is JSON");
        let metadata = encoded.pointer(pointer).expect("wire carries metadata");
        assert_eq!(metadata["session_id"], "header-id");
        assert_eq!(metadata["other"], "keep");

        decoded.body_mut().session_id = None;
        let encoded = translator
            .encode_http_request(&decoded, protocol)
            .expect("request encodes");
        let encoded: Value =
            serde_json::from_slice(&encoded.wire.into_body()).expect("request body is JSON");
        let metadata = encoded.pointer(pointer).expect("wire carries metadata");
        assert_eq!(metadata, &json!({"other":"keep"}));
    }
}

#[tokio::test]
async fn configured_session_header_uses_the_normalized_id() {
    let name = HeaderName::from_static("x-session-id");
    let translator = Translator::builder()
        .forward_headers(vec![name.clone()])
        .build();
    let raw = request(
        "/v1/responses",
        &json!({"model":"m","input":"hello","metadata":{"session_id":"wire-id"}}),
    );
    let mut decoded = translator
        .decode_http_request(raw)
        .expect("request decodes");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .expect("Gemini request encodes");
    assert_eq!(encoded.wire.headers()[&name], "wire-id");
    let encoded: Value =
        serde_json::from_slice(&encoded.wire.into_body()).expect("request body is JSON");
    assert_eq!(encoded["labels"]["session_id"], "wire-id");

    let encoded = translator
        .encode_http_request(&decoded, Protocol::Messages)
        .expect("request encodes");
    assert_eq!(encoded.wire.headers()[&name], "wire-id");
    let encoded: Value =
        serde_json::from_slice(&encoded.wire.into_body()).expect("request body is JSON");
    assert!(encoded.get("metadata").is_none());

    decoded.body_mut().session_id = None;
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Messages)
        .expect("request encodes");
    assert!(!encoded.wire.headers().contains_key(name));
}

#[tokio::test]
async fn encoded_requests_strip_credentials_queries_and_hop_by_hop_headers() {
    let translator = Translator::default();
    let mut raw = request(
        "/v1beta/models/gemini-3-flash-preview:streamGenerateContent?key=secret",
        &json!({"contents":[{"role":"user","parts":[{"text":"hello"}]}]}),
    );
    raw.headers_mut()
        .insert("authorization", HeaderValue::from_static("Bearer secret"));
    raw.headers_mut()
        .insert("x-api-key", HeaderValue::from_static("secret"));
    raw.headers_mut()
        .insert("x-goog-api-key", HeaderValue::from_static("secret"));
    raw.headers_mut()
        .insert("cookie", HeaderValue::from_static("session=secret"));
    raw.headers_mut()
        .insert("connection", HeaderValue::from_static("keep-alive"));
    let decoded = translator
        .decode_http_request(raw)
        .expect("request decodes");
    let encoded = translator
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .expect("request encodes");
    assert_eq!(encoded.wire.uri().query(), Some("alt=sse"));
    assert!(encoded.wire.headers().get("authorization").is_none());
    assert!(encoded.wire.headers().get("x-api-key").is_none());
    assert!(encoded.wire.headers().get("x-goog-api-key").is_none());
    assert!(encoded.wire.headers().get("cookie").is_none());
    assert!(encoded.wire.headers().get("connection").is_none());
}

#[tokio::test]
async fn regenerated_sse_discards_original_body_and_connection_headers() {
    let translator = Translator::default();
    let client = ClientContext::new(Endpoint::from(Protocol::Responses).with_stream(true));
    for upstream_is_stream in [false, true] {
        let wire_body = if upstream_is_stream {
            body(
                "data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
            )
        } else {
            body(
                r#"{"id":"c","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#,
            )
        };
        let encoding = if upstream_is_stream {
            "text/event-stream"
        } else {
            "application/json"
        };
        let wire = Response::builder()
            .header(header::CONTENT_TYPE, encoding)
            .header(header::CONTENT_LENGTH, 1)
            .header(header::ETAG, "\"upstream\"")
            .header(header::CONNECTION, "x-upstream-only")
            .header("x-upstream-only", "upstream framing")
            .header("x-request-id", "request-123")
            .body(wire_body)
            .expect("test response is valid");
        let decoded = translator
            .decode_response(wire, Protocol::ChatCompletions)
            .await
            .expect("upstream response decodes");
        let encoded = translator
            .encode_response(decoded, &client)
            .await
            .expect("response encodes");
        for name in ["content-length", "etag", "connection", "x-upstream-only"] {
            assert!(
                !encoded.headers().contains_key(name),
                "unexpected header {name}"
            );
        }
        assert_eq!(encoded.headers()[header::CONTENT_TYPE], "text/event-stream");
        assert_eq!(encoded.headers()["x-request-id"], "request-123");
        let bytes = collect_body(encoded.into_body()).await;
        assert!(
            std::str::from_utf8(&bytes)
                .expect("SSE is UTF-8")
                .contains("response.completed")
        );
    }
}

#[test]
fn forwarding_excludes_connection_fields_and_keeps_encoder_headers() {
    let translator = Translator::builder()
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
    let decoded = translator.decode_http_request(raw).unwrap();
    let wire = translator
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

#[tokio::test]
async fn model_responses_share_one_header_allowlist() {
    let translator = Translator::default();
    let cases: [(&[u8], &str, StatusCode, bool); 4] = [
        (CHAT_RESPONSE, "application/json", StatusCode::OK, false),
        (CHAT_RESPONSE, "application/json", StatusCode::OK, true),
        (
            b"data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
            "text/event-stream",
            StatusCode::OK,
            true,
        ),
        (
            br#"{"error":{"message":"slow down","type":"rate_limit_error"}}"#,
            "application/json",
            StatusCode::TOO_MANY_REQUESTS,
            false,
        ),
    ];
    for (payload, content_type, status, stream) in cases {
        for client_protocol in [Protocol::ChatCompletions, Protocol::Messages] {
            let mut upstream = Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, content_type)
                .header(header::CONNECTION, "X-RateLimit-Limit-Tokens")
                .header("x-ratelimit-limit-tokens", "200");
            for (name, value) in upstream_headers() {
                upstream = upstream.header(name, value);
            }
            let upstream = upstream.body(body(Bytes::from_static(payload))).unwrap();
            let decoded = translator
                .decode_response(upstream, Protocol::ChatCompletions)
                .await
                .unwrap();
            let client = ClientContext::new(Endpoint::from(client_protocol).with_stream(stream));
            let encoded = translator.encode_response(decoded, &client).await.unwrap();
            let context = format!("{client_protocol} {status} stream={stream}");
            assert_forwarded(encoded.headers(), &context);
            assert!(
                !encoded.headers().contains_key("x-ratelimit-limit-tokens"),
                "{context}"
            );
            assert!(
                encoded.headers().contains_key(header::CONTENT_TYPE),
                "{context}"
            );
        }
    }
}

#[tokio::test]
async fn provider_text_error_survives_http_and_json_encoding() {
    const MESSAGE: &str = "upstream unavailable\n";
    let translator = Translator::default();
    let protocol = Protocol::ChatCompletions;
    let client = ClientContext::new(protocol);
    let upstream = || {
        Response::builder()
            .status(StatusCode::BAD_GATEWAY)
            .header(header::CONTENT_TYPE, "text/plain")
            .body(body(Bytes::from_static(MESSAGE.as_bytes())))
            .unwrap()
    };

    let decoded = translator
        .decode_response(upstream(), protocol)
        .await
        .unwrap();
    let http = translator.encode_response(decoded, &client).await.unwrap();
    assert_eq!(http.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(http.headers()[header::CONTENT_TYPE], "application/json");
    let http: Value = serde_json::from_slice(&collect_body(http.into_body()).await).unwrap();
    assert_eq!(http["error"]["message"], MESSAGE);

    let decoded = translator
        .decode_response(upstream(), protocol)
        .await
        .unwrap();
    let json = translator
        .encode_generation(decoded, &client)
        .await
        .unwrap();
    assert_eq!(json.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(json.headers()[header::CONTENT_TYPE], "application/json");
    let GenerationBody::Json(raw) = json.into_body() else {
        panic!("expected a JSON error");
    };
    let json: Value = serde_json::from_str(raw.get()).unwrap();
    assert_eq!(json["error"]["message"], MESSAGE);
}

#[tokio::test]
async fn passthrough_responses_withhold_the_never_list() {
    let translator = Translator::default();
    let mut upstream = Response::builder().header(header::CONTENT_TYPE, "application/octet-stream");
    for (name, value) in upstream_headers() {
        upstream = upstream.header(name, value);
    }
    let upstream = upstream.body(body(Bytes::from_static(b"raw"))).unwrap();
    let request = Request::get("/v1/files").body(Bytes::new()).unwrap();
    let prepared = translator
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
    let translator = Translator::default();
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
        ("x-custom", "kept"),
    ] {
        raw.headers_mut()
            .insert(name, HeaderValue::from_static(value));
    }
    let decoded = translator.decode_http_request(raw).unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(
        encoded.wire.uri().path_and_query().unwrap().as_str(),
        "/v1/files/upload?alt=sse"
    );
    let headers = encoded.wire.headers();
    assert_eq!(headers["x-custom"], "kept");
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
    ] {
        assert!(!headers.contains_key(name), "{name} is dropped");
    }
}

#[test]
fn model_requests_never_forward_azure_api_keys() {
    let translator = Translator::builder()
        .forward_headers(vec![
            HeaderName::from_static("api-key"),
            HeaderName::from_static("x-trace"),
        ])
        .build();
    let mut raw = request(
        "/v1/chat/completions",
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}]}),
    );
    raw.headers_mut()
        .insert("api-key", HeaderValue::from_static("azure"));
    raw.headers_mut()
        .insert("x-trace", HeaderValue::from_static("t"));
    let decoded = translator.decode_http_request(raw).unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    assert!(!encoded.wire.headers().contains_key("api-key"));
    assert_eq!(encoded.wire.headers()["x-trace"], "t");
}

#[test]
fn anthropic_oauth_betas_are_not_forwarded() {
    let translator = Translator::default();
    let mut raw = request(
        "/v1/messages",
        &json!({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}),
    );
    raw.headers_mut().insert(
        "anthropic-beta",
        HeaderValue::from_static("oauth-2025-04-20, context-1m-2025-08-07"),
    );
    let decoded = translator.decode_http_request(raw).unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(
        encoded.wire.headers()["anthropic-beta"],
        "context-1m-2025-08-07"
    );

    let mut raw = request(
        "/v1/messages",
        &json!({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}),
    );
    raw.headers_mut().insert(
        "anthropic-beta",
        HeaderValue::from_static("oauth-2025-04-20"),
    );
    let decoded = translator.decode_http_request(raw).unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    assert!(!encoded.wire.headers().contains_key("anthropic-beta"));
}

#[test]
fn native_file_requests_preserve_their_passthrough_body() {
    let translator = Translator::default();
    let bytes = Bytes::from_static(&[0, 255]);
    let request = translator
        .decode_http_request(Request::post("/files").body(bytes.clone()).unwrap())
        .unwrap();

    let encoded = translator
        .encode_http_request(&request, Protocol::Messages)
        .unwrap();
    assert_eq!(encoded.wire.into_body(), bytes);
}
