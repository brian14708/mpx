use bytes::Bytes;
use http::{HeaderName, HeaderValue, Request};
use mpx_codec::{Error, RequestExt as _, Transcoder};
use mpx_model::Protocol;
use mpx_tower::transport::HttpTranscoder as _;
use rstest::rstest;
use serde_json::{Value, json};

use crate::request;

#[rstest]
#[case::responses_client_metadata(Protocol::Responses, r#"{"client_metadata":{"session_id":"a"}}"#, &[], Some("a"))]
#[case::responses_trimmed_session_id(Protocol::Responses, r#"{"session_id":"  a  "}"#, &[], Some("a"))]
#[case::responses_blank_session_id(Protocol::Responses, r#"{"session_id":"  "}"#, &[], None)]
#[case::responses_numeric_session_id(Protocol::Responses, r#"{"session_id":7}"#, &[], None)]
#[case::responses_matching_metadata_and_top_level(Protocol::Responses, r#"{"metadata":{"session_id":"a"},"session_id":"a"}"#, &[], Some("a"))]
#[case::responses_body_wins_over_thread_id(Protocol::Responses, r#"{"session_id":"a"}"#, &[("thread-id", "t")], Some("a"))]
#[case::responses_thread_id_fallback(Protocol::Responses, "{}", &[("thread-id", "t")], Some("t"))]
#[case::responses_ignores_claude_header(Protocol::Responses, "{}", &[("x-claude-code-session-id", "c")], None)]
#[case::responses_reconciles_matching_headers(Protocol::Responses, r#"{"metadata":{"session_id":"x"}}"#, &[("x-session-id", "x"), ("x-session-affinity", "x")], Some("x"))]
#[case::messages_user_id_object(Protocol::Messages, r#"{"metadata":{"user_id":{"session_id":"s1"}}}"#, &[], Some("s1"))]
#[case::messages_user_id_json_string(Protocol::Messages, r#"{"metadata":{"user_id":"{\"session_id\":\"current\",\"device_id\":\"device\"}"}}"#, &[], Some("current"))]
#[case::messages_matching_claude_header(Protocol::Messages, r#"{"metadata":{"user_id":{"session_id":"s1"}}}"#, &[("claude-code-session-id", "s1")], Some("s1"))]
#[case::messages_ignores_openai_session_header(Protocol::Messages, "{}", &[("session_id", "other")], None)]
#[case::messages_ignores_thread_id_header(Protocol::Messages, "{}", &[("thread-id", "other")], None)]
#[case::chat_matching_metadata_and_header(Protocol::ChatCompletions, r#"{"metadata":{"session_id":"c"}}"#, &[("session-id", "c")], Some("c"))]
#[case::chat_ignores_top_level_and_thread_id(Protocol::ChatCompletions, r#"{"session_id":"top"}"#, &[("thread-id", "t")], None)]
#[case::gemini_matching_labels_and_header(Protocol::GenerateContent, r#"{"labels":{"session_id":"g"}}"#, &[("x-session-id", "g")], Some("g"))]
#[case::gemini_ignores_openai_session_header(Protocol::GenerateContent, r#"{"labels":{"session_id":"h"}}"#, &[("session_id", "g")], Some("h"))]
fn session_sources_are_reconciled_and_forwarded(
    #[case] protocol: Protocol,
    #[case] extra: &str,
    #[case] headers: &[(&'static str, &'static str)],
    #[case] expected: Option<&str>,
) {
    let transcoder = Transcoder::builder()
        .forward_headers(vec![HeaderName::from_static("x-session-id")])
        .build();
    let mut raw = session_request(protocol, extra);
    for &(name, value) in headers {
        raw.headers_mut()
            .append(name, HeaderValue::from_static(value));
    }
    let path = raw.uri().clone();
    let decoded = transcoder.decode_http_request(raw).unwrap();
    assert_eq!(
        decoded.body().session_id.as_deref(),
        expected,
        "{path} {headers:?}"
    );
    let client = decoded.context().unwrap().endpoint().unwrap().protocol();
    for upstream in [client, Protocol::ChatCompletions, Protocol::Messages] {
        let wire = transcoder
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

#[test]
fn session_id_reencoding_uses_normalized_value_and_drops_cleared_header() {
    let transcoder = Transcoder::builder()
        .forward_headers(vec![HeaderName::from_static("x-session-id")])
        .build();
    let mut decoded = transcoder
        .decode_http_request(request(
            "/v1/responses",
            &json!({"model":"m","input":"hello","metadata":{"session_id":"wire-id"}}),
        ))
        .expect("request decodes");
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::GenerateContent)
        .expect("Gemini request encodes");
    assert_eq!(encoded.wire.headers()["x-session-id"], "wire-id");
    let encoded_json: Value =
        serde_json::from_slice(&encoded.wire.into_body()).expect("request body is JSON");
    assert_eq!(encoded_json["labels"]["session_id"], "wire-id");

    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::Messages)
        .expect("request encodes");
    assert_eq!(encoded.wire.headers()["x-session-id"], "wire-id");
    let encoded_json: Value =
        serde_json::from_slice(&encoded.wire.into_body()).expect("request body is JSON");
    assert!(encoded_json.get("metadata").is_none());

    decoded.body_mut().session_id = None;
    let encoded = transcoder
        .encode_http_request(&decoded, Protocol::Messages)
        .expect("request encodes");
    assert!(!encoded.wire.headers().contains_key("x-session-id"));
}

#[rstest]
#[case::responses_client_metadata_vs_metadata(Protocol::Responses, r#"{"client_metadata":{"session_id":"b"},"metadata":{"session_id":"a"}}"#, &[])]
#[case::responses_metadata_vs_top_level(Protocol::Responses, r#"{"metadata":{"session_id":"a"},"session_id":"b"}"#, &[])]
#[case::responses_client_metadata_vs_top_level(Protocol::Responses, r#"{"client_metadata":{"session_id":"a"},"session_id":"b"}"#, &[])]
#[case::responses_body_vs_header(Protocol::Responses, r#"{"session_id":"a"}"#, &[("session_id", "b")])]
#[case::responses_conflicting_session_headers(Protocol::Responses, "{}", &[("session-id", "a"), ("session_id", "b")])]
#[case::responses_conflicting_thread_headers(Protocol::Responses, "{}", &[("thread-id", "a"), ("thread-id", "b")])]
#[case::responses_metadata_vs_deepseek_header(Protocol::Responses, r#"{"metadata":{"session_id":"x"}}"#, &[("x-deepseek-harness-session-id", "d")])]
#[case::messages_metadata_vs_user_id(Protocol::Messages, r#"{"metadata":{"session_id":"s0","user_id":{"session_id":"s1"}}}"#, &[])]
#[case::messages_user_id_vs_claude_header(Protocol::Messages, r#"{"metadata":{"user_id":{"session_id":"s1"}}}"#, &[("x-claude-code-session-id", "s2")])]
#[case::chat_metadata_vs_header(Protocol::ChatCompletions, r#"{"metadata":{"session_id":"c"}}"#, &[("session-id", "d")])]
fn conflicting_session_sources_are_rejected(
    #[case] expected_protocol: Protocol,
    #[case] extra: &str,
    #[case] headers: &[(&'static str, &'static str)],
) {
    let transcoder = Transcoder::default();
    let mut raw = session_request(expected_protocol, extra);
    for &(name, value) in headers {
        raw.headers_mut()
            .append(name, HeaderValue::from_static(value));
    }
    let result = transcoder.decode_http_request(raw);
    assert!(
        matches!(
            &result,
            Err(Error::InvalidRequest { protocol, message })
                if *protocol == Some(expected_protocol) && message == "conflicting session identifiers"
        ),
        "{result:?}"
    );
}

#[test]
fn forwarded_session_aliases_follow_edits_and_respect_independent_thread_ids() {
    let aliases = [
        "x-session-affinity",
        "x-deepseek-harness-session-id",
        "session_id",
        "session-id",
    ];
    let t = Transcoder::builder()
        .forward_headers(
            aliases
                .into_iter()
                .chain(["thread-id", "x-session-id"])
                .map(HeaderName::from_static)
                .collect(),
        )
        .build();
    for primary in [true, false] {
        let mut raw = request("/v1/responses", &json!({"model":"m","input":"hi"}));
        if primary {
            for name in aliases {
                raw.headers_mut()
                    .insert(name, HeaderValue::from_static("original"));
            }
        }
        raw.headers_mut()
            .insert("thread-id", HeaderValue::from_static("thread"));
        let mut decoded = t.decode_http_request(raw).unwrap();
        for next in [Some("edited"), None] {
            decoded.body_mut().session_id = next.map(str::to_owned);
            let encoded = t
                .encode_http_request(&decoded, Protocol::ChatCompletions)
                .unwrap();
            let get = |key: &str| encoded.wire.headers().get(key).map(|v| v.to_str().unwrap());
            for name in aliases {
                assert_eq!(get(name), if primary { next } else { None }, "{name}");
            }
            assert_eq!(get("x-session-id"), next);
            assert_eq!(
                get("thread-id"),
                if primary { Some("thread") } else { next }
            );
        }
    }
}

#[test]
fn session_ids_round_trip_through_provider_bodies() {
    let transcoder = Transcoder::default();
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
        let decoded = transcoder
            .decode_http_request(raw())
            .expect("request decodes");
        assert_eq!(decoded.body().session_id.as_deref(), Some("wire-id"));
        let unchanged = transcoder
            .encode_http_request(&decoded, protocol)
            .expect("request encodes");
        let actual = transcoder
            .decode_http_request(unchanged.wire)
            .expect("encoded request decodes");
        assert_eq!(actual.body(), decoded.body());

        let mut with_header = raw();
        with_header
            .headers_mut()
            .insert("x-session-id", HeaderValue::from_static("header-id"));
        assert!(transcoder.decode_http_request(with_header.clone()).is_err());
        with_header
            .headers_mut()
            .insert("x-session-id", HeaderValue::from_static("wire-id"));
        let mut decoded = transcoder
            .decode_http_request(with_header)
            .expect("matching session IDs");
        decoded.body_mut().session_id = Some("header-id".to_owned());

        let encoded = transcoder
            .encode_http_request(&decoded, protocol)
            .expect("request encodes");
        let encoded: Value =
            serde_json::from_slice(&encoded.wire.into_body()).expect("request body is JSON");
        let metadata = encoded.pointer(pointer).expect("wire carries metadata");
        assert_eq!(metadata["session_id"], "header-id");
        assert_eq!(metadata["other"], "keep");

        decoded.body_mut().session_id = None;
        let encoded = transcoder
            .encode_http_request(&decoded, protocol)
            .expect("request encodes");
        let encoded: Value =
            serde_json::from_slice(&encoded.wire.into_body()).expect("request body is JSON");
        let metadata = encoded.pointer(pointer).expect("wire carries metadata");
        assert_eq!(metadata, &json!({"other":"keep"}));
    }
}

fn session_request(protocol: Protocol, extra_json: &str) -> Request<Bytes> {
    let fields: Value = serde_json::from_str(extra_json).expect("extra JSON is valid");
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
        Protocol::Interactions => unreachable!("unsupported session test protocol"),
    };
    body.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    request(path, &body)
}
