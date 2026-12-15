//! End-to-end redaction contracts for the Tower gateway.

use mpx_tower::transport::Body;
use std::fmt::Write as _;

use bytes::Bytes;
use http::{Request, Response, StatusCode, Uri, header};
use http_body_util::{BodyExt, Full};
use mpx_codec::{Endpoint, RequestExt as _, Transcoder, UpstreamScope};
use mpx_model::Protocol;
use mpx_redact::{Matcher, Redactor, Replacement, ReplacementMap, Rules, Slot};
use mpx_tower::{Ingress, IngressLayer, Upstream, UpstreamService};
use mpx_tower::{Redaction, RedactionLayer};
use serde_json::{Value, json};
use tower::{ServiceBuilder, ServiceExt, service_fn};

#[path = "../../mpx-redact/tests/common/mod.rs"]
mod common;

use common::email_matcher;

const SECRET: &str = "Nightjar Project";

fn replacement() -> Replacement {
    Replacement::marker("SECRET").unwrap()
}

/// Builds ingress → redaction → upstream with the default transcoder.
fn gateway<T>(
    transport: T,
    layer: RedactionLayer,
    protocol: Protocol,
) -> Ingress<Redaction<UpstreamService<T>>> {
    let transcoder = Transcoder::default();
    ServiceBuilder::new()
        .layer(IngressLayer::new(transcoder.clone()))
        .layer(layer)
        .service(
            UpstreamService::new(transport, transcoder).default_upstream(Upstream::new(
                protocol,
                Uri::from_static("https://upstream.example"),
            )),
        )
}

#[tokio::test]
async fn redaction_scrubs_opaque_cache_metadata_even_without_visible_matches() {
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let wire: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(!std::str::from_utf8(&bytes).unwrap().contains(SECRET));
        assert_eq!(wire["prompt_cache_options"], json!({"mode":"implicit"}));
        assert!(
            wire["messages"][0]["content"]
                .to_string()
                .contains("public")
        );
        assert!(
            !std::str::from_utf8(&bytes)
                .unwrap()
                .contains("prompt_cache_breakpoint")
        );
        Ok::<_, mpx_tower::BoxError>(Response::new(Full::new(Bytes::from_static(
            br#"{"id":"r","model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"done"}}]}"#,
        ))))
    });
    let service = gateway(
        transport,
        RedactionLayer::new(Rules::new([(Matcher::literal(SECRET), replacement())])),
        Protocol::ChatCompletions,
    );
    let input = json!({"model":"gpt-5.6-sol","prompt_cache_options":{"mode":"implicit","vendor":SECRET},
        "messages":[{"role":"user","content":[{"type":"text","text":"public",
        "prompt_cache_breakpoint":{"mode":"explicit","vendor":SECRET}}, {"type":"text","text":"suffix"}]}]});
    let mut request = Request::post("/v1/chat/completions")
        .body(Full::new(Bytes::from(input.to_string())))
        .unwrap();
    let context = request.context_mut();
    context.set_source_prompt_cache_scope(UpstreamScope {
        protocol: Protocol::ChatCompletions,
        base_uri: Uri::from_static("https://upstream.example"),
        account_id: None,
    });
    let response = service.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn redaction_rejects_opaque_cache_prewarm_before_dispatch() {
    async fn unexpected_dispatch(
        _: Request<Body>,
    ) -> Result<Response<Full<Bytes>>, mpx_tower::BoxError> {
        panic!("redaction must not dispatch a prewarm as normal generation");
    }

    let service = gateway(
        service_fn(unexpected_dispatch),
        RedactionLayer::new(Rules::new([])),
        Protocol::Responses,
    );
    let input = json!({"model":"gpt-5.6-sol","input":"public",
        "prompt_cache_options":{"mode":"implicit","prewarm":true,"vendor":SECRET}});
    let request = Request::post("/v1/responses")
        .body(Full::new(Bytes::from(input.to_string())))
        .unwrap();
    let response = service.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let error = std::str::from_utf8(&body).unwrap();
    assert!(error.contains("prewarm"));
    assert!(!error.contains(SECRET));
}

#[tokio::test]
async fn redaction_keeps_typed_cache_marks_on_the_masked_blocks() {
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let wire: Value = serde_json::from_slice(&bytes).unwrap();
        let parts = &wire["messages"][0]["content"];
        assert!(!std::str::from_utf8(&bytes).unwrap().contains(SECRET));
        assert_eq!(
            parts[0]["cache_control"],
            json!({"type":"ephemeral","ttl":"1h"})
        );
        assert_eq!(parts[1]["text"], "suffix");
        assert!(parts[1].get("cache_control").is_none());
        Ok::<_, mpx_tower::BoxError>(Response::new(Full::new(Bytes::from_static(
            br#"{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"done"}],"stop_reason":"end_turn"}"#,
        ))))
    });
    let service = gateway(
        transport,
        RedactionLayer::new(Rules::new([(Matcher::literal(SECRET), replacement())])),
        Protocol::Messages,
    );
    let input = json!({"model":"claude-sonnet-4-8","max_tokens":32,"messages":[{"role":"user","content":[
        {"type":"text","text":SECRET,"cache_control":{"type":"ephemeral","ttl":"1h"}},
        {"type":"text","text":"suffix"}]}]});
    let request = Request::post("/v1/messages")
        .body(Full::new(Bytes::from(input.to_string())))
        .unwrap();
    let response = service.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn masks_and_restores_provider_extension_values() {
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let request: Value = serde_json::from_slice(&bytes).unwrap();
        let message = &request["messages"][0];
        let alias = message["vendor_message"]["value"].as_str().unwrap();
        assert_ne!(alias, SECRET);
        assert!(!std::str::from_utf8(&bytes).unwrap().contains(SECRET));
        assert_eq!(message["content"][0]["vendor_block"]["value"], alias);
        let response = json!({
            "id":"r","model":"m","vendor_response":[alias],
            "choices":[{"index":0,"finish_reason":"stop","vendor_choice":alias,
                "message":{"role":"assistant","content":"hi","vendor_message":alias}}]
        });
        Ok::<_, mpx_tower::BoxError>(Response::new(Full::new(Bytes::from(response.to_string()))))
    });
    let rules = Rules::new([(Matcher::literal(SECRET), replacement())]);
    let service = gateway(
        transport,
        RedactionLayer::new(rules),
        Protocol::ChatCompletions,
    );
    let input = json!({"model":"m","messages":[{"role":"user",
        "vendor_message":{"value":SECRET},
        "content":[{"type":"text","text":"hi","vendor_block":{"value":SECRET}}]
    }]});
    let response = service
        .oneshot(
            Request::post("/v1/chat/completions")
                .body(Full::new(Bytes::from(input.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let output: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(output["vendor_response"], json!([SECRET]));
    assert_eq!(output["choices"][0]["vendor_choice"], SECRET);
    assert_eq!(output["choices"][0]["message"]["vendor_message"], SECRET);
}

#[tokio::test]
async fn masks_promoted_request_fields_and_restores_service_tier() {
    const FIELDS: [&str; 4] = [
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "service_tier",
    ];
    for stream in [false, true] {
        let transport = service_fn(move |request: Request<Body>| async move {
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let request: Value = serde_json::from_slice(&bytes).unwrap();
            let alias = request["service_tier"].as_str().unwrap();
            assert_ne!(alias, SECRET);
            for field in FIELDS {
                assert_eq!(request[field], alias, "{field} bypassed redaction");
            }
            let response = json!({
                "id":"r","model":"m","service_tier":alias,
                "choices":[{"index":0,"finish_reason":"stop",
                    "message":{"role":"assistant","content":"hi"},
                    "delta":{"role":"assistant","content":"hi"}}]
            });
            let mut wire = Response::builder();
            let body = if stream {
                wire = wire.header(header::CONTENT_TYPE, "text/event-stream");
                format!("data: {response}\n\ndata: [DONE]\n\n")
            } else {
                response.to_string()
            };
            Ok::<_, mpx_tower::BoxError>(wire.body(Full::new(Bytes::from(body))).unwrap())
        });
        let service = gateway(
            transport,
            RedactionLayer::new(Rules::new([(Matcher::literal(SECRET), replacement())])),
            Protocol::ChatCompletions,
        );
        let mut input =
            json!({"model":"m","stream":stream,"messages":[{"role":"user","content":"hi"}]});
        for field in FIELDS {
            input[field] = json!(SECRET);
        }
        let response = service
            .oneshot(
                Request::post("/v1/chat/completions")
                    .body(Full::new(Bytes::from(input.to_string())))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        if stream {
            let has_restored_tier = std::str::from_utf8(&bytes)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|data| serde_json::from_str::<Value>(data).ok())
                .any(|event| event["service_tier"] == SECRET);
            assert!(has_restored_tier, "{bytes:?}");
        } else {
            let output: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(output["service_tier"], SECRET);
        }
    }
}

#[tokio::test]
async fn session_id_scopes_redaction_markers_and_aliases() {
    let rules = Rules::new([
        (Matcher::literal(SECRET), replacement()),
        (
            email_matcher(),
            Replacement::template("{}@example.com", [Slot::base16(16)]).unwrap(),
        ),
    ]);
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let text = body["messages"][0]["content"].as_str().unwrap();
        Ok::<_, mpx_tower::BoxError>(echo(text, false))
    });
    let gateway = gateway(
        transport,
        RedactionLayer::new(rules)
            .with_hmac_key(b"gateway-test-secret")
            .with_replacement_map(),
        Protocol::ChatCompletions,
    );
    let send = |session_id: &str| {
        let gateway = gateway.clone();
        let text = format!("{SECRET}, alice@corp.test");
        let request = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-session-id", session_id)
            .body(Full::new(Bytes::from(
                json!({"model":"gpt-5.6-sol","messages":[{"role":"user","content":text}]})
                    .to_string(),
            )))
            .unwrap();
        async move {
            let response = gateway.oneshot(request).await.unwrap();
            let replacements = response.extensions().get::<ReplacementMap>().unwrap();
            let issued = [SECRET, "alice@corp.test"].map(|value| {
                replacements
                    .entries()
                    .find_map(|(replacement, original)| {
                        (original == value).then(|| replacement.to_owned())
                    })
                    .unwrap()
            });
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                body["choices"][0]["message"]["content"],
                format!("echo {text}")
            );
            issued
        }
    };
    let [marker, alias] = send("session-a").await;
    let secret_rules = Rules::new([(Matcher::literal(SECRET), replacement())]);
    let expected_marker = Redactor::new(&secret_rules)
        .with_hmac_key(b"gateway-test-secret")
        .with_scope("session-a")
        .mask(SECRET)
        .unwrap()
        .into_owned();
    assert_eq!(marker, expected_marker);
    assert_eq!(send("session-a").await, [marker.clone(), alias.clone()]);
    let [other_marker, other_alias] = send("session-b").await;
    assert_ne!(marker, other_marker);
    assert_ne!(alias, other_alias);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the contract verifies structured field redaction and streamed argument restoration together"
)]
async fn redacts_structured_tool_fields_and_restores_streamed_arguments() {
    for upstream_streams in [false, true] {
        let transport = service_fn(move |request: Request<Body>| async move {
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            let encoded = body.to_string();
            assert!(!encoded.contains("alice@example.org"), "{encoded}");
            let arguments = body["messages"][1]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap();
            let arguments_value: Value = serde_json::from_str(arguments).unwrap();
            assert!(
                arguments_value["email"]
                    .as_str()
                    .is_some_and(|value| value.starts_with("{{SECRET_"))
            );

            if upstream_streams {
                let split = arguments.len() / 2;
                let first = &arguments[..split];
                let second = &arguments[split..];
                let frames = [
                    json!({
                        "id": "tool-stream",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "gpt-5.6-sol",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [{"index": 0, "id": "call-2", "type": "function", "function": {"name": "lookup", "arguments": first}}]}, "finish_reason": null}]
                    }),
                    json!({
                        "id": "tool-stream",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "gpt-5.6-sol",
                        "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": second}}]}, "finish_reason": null}]
                    }),
                    json!({
                        "id": "tool-stream",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "gpt-5.6-sol",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
                    }),
                ];
                let mut payload = String::new();
                for frame in frames {
                    write!(&mut payload, "data: {frame}\n\n").unwrap();
                }
                payload.push_str("data: [DONE]\n\n");
                Ok::<_, mpx_tower::BoxError>(
                    Response::builder()
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Full::new(Bytes::from(payload)))
                        .unwrap(),
                )
            } else {
                Ok::<_, mpx_tower::BoxError>(
                    Response::builder()
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Full::new(Bytes::from(
                            json!({
                                "id": "tool-response",
                                "object": "chat.completion",
                                "created": 0,
                                "model": "gpt-5.6-sol",
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "tool_calls": [{"id": "call-2", "type": "function", "function": {"name": "lookup", "arguments": arguments}}]
                                    },
                                    "finish_reason": "tool_calls"
                                }]
                            })
                            .to_string(),
                        )))
                        .unwrap(),
                )
            }
        });
        let rules = Rules::new([(email_matcher(), replacement())]);
        let gateway = gateway(
            transport,
            RedactionLayer::new(rules).with_hmac_key(b"gateway-test-secret"),
            Protocol::ChatCompletions,
        );
        let request = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(
                json!({
                    "model": "gpt-5.6-sol",
                    "stream": upstream_streams,
                    "metadata": {"contact": "alice@example.org"},
                    "tools": [{"type": "function", "function": {
                        "name": "lookup",
                        "description": "Contact alice@example.org",
                        "parameters": {"type": "object", "properties": {"email": {"type": "string", "description": "alice@example.org"}}}
                    }}],
                    "messages": [
                        {"role": "user", "content": "alice@example.org"},
                        {"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{\"email\":\"alice@example.org\"}"}}]},
                        {"role": "tool", "tool_call_id": "call-1", "content": "alice@example.org"}
                    ]
                })
                .to_string(),
            )))
            .unwrap();
        let response = gateway.oneshot(request).await.unwrap();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        if upstream_streams {
            assert_eq!(
                streamed_tool_arguments(std::str::from_utf8(&body).unwrap()),
                r#"{"email":"alice@example.org"}"#
            );
        } else {
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
                r#"{"email":"alice@example.org"}"#
            );
        }
    }
}

#[tokio::test]
async fn zero_hit_redaction_preserves_gemini_request_contents() {
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let result = body["contents"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|content| content["parts"].as_array().into_iter().flatten())
            .find_map(|part| part.get("functionResponse"))
            .expect("function result reaches upstream");
        assert_eq!(result["response"]["sibling"], "keep");
        Ok::<_, mpx_tower::BoxError>(
            Response::builder()
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from_static(
                    br#"{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}"#,
                )))
                .unwrap(),
        )
    });
    let rules = Rules::new([(email_matcher(), replacement())]);
    let gateway = gateway(
        transport,
        RedactionLayer::new(rules)
            .with_hmac_key(b"gateway-test-secret")
            .with_replacement_map(),
        Protocol::GenerateContent,
    );
    let request = Request::post("/v1beta/models/gemini-3-flash-preview:generateContent")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(
            br#"{"contents":[{"role":"model","parts":[{"functionCall":{"id":"call-1","name":"lookup","args":{}}}]},{"role":"user","parts":[{"functionResponse":{"id":"call-1","name":"lookup","response":{"output":"safe","sibling":"keep"}}}]}]}"#,
        )))
        .unwrap();
    let response = gateway.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let replacements = response.extensions().get::<ReplacementMap>().unwrap();
    assert!(replacements.is_empty());
}

#[tokio::test]
async fn masking_structured_tool_result_keeps_json_siblings() {
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        // The re-encoded history gains a leading user turn: Gemini rejects
        // one that opens with a model function call.
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["response"],
            json!({"output": "\"", "sibling": "keep"})
        );
        Ok::<_, mpx_tower::BoxError>(
            Response::builder()
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from_static(
                    br#"{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}"#,
                )))
                .unwrap(),
        )
    });
    let rules = Rules::new([(Matcher::literal("secret"), Replacement::mask("\""))]);
    let gateway = gateway(
        transport,
        RedactionLayer::new(rules)
            .with_hmac_key(b"gateway-test-secret")
            .with_replacement_map(),
        Protocol::GenerateContent,
    );
    let tool_output = json!({"output":"secret","sibling":"keep"});
    for (path, payload) in [
        (
            "/v1/chat/completions",
            json!({
                "model": "gpt-5.6-sol",
                "messages": [
                    {"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "call-1", "content": tool_output.to_string()}
                ]
            }),
        ),
        (
            "/v1beta/models/gemini-3-flash-preview:generateContent",
            json!({
                "contents": [
                    {"role":"model","parts":[{"functionCall":{"id":"call-1","name":"lookup","args":{}}}]},
                    {"role":"user","parts":[{"functionResponse":{"id":"call-1","name":"lookup","response":tool_output}}]}
                ]
            }),
        ),
    ] {
        let request = Request::post(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(payload.to_string())))
            .unwrap();
        let response = gateway.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let replacements = response.extensions().get::<ReplacementMap>().unwrap();
        assert!(replacements.is_empty());
        assert_eq!(
            replacements.forward_entries().collect::<Vec<_>>(),
            [("secret", "\"")]
        );
    }
}

#[tokio::test]
async fn alias_collision_falls_back_and_restores_the_stream() {
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let request: Value = serde_json::from_slice(&bytes).unwrap();
        let text = request["messages"][0]["content"].as_str().unwrap();
        let (named, tail) = text.split_once(", ").unwrap();
        let (fallback, project) = tail.split_once(", ").unwrap();
        assert_eq!(named, "cedar-cedar@example.com");
        assert!(fallback.starts_with("{{FALLBACK_"));
        let digits = project.strip_prefix("project-cedar-").unwrap();
        assert_eq!(digits.len(), 4);
        assert!(digits.bytes().all(|byte| byte.is_ascii_digit()));
        Ok::<_, mpx_tower::BoxError>(echo(text, true))
    });
    let words = Slot::wordlist(["cedar"]).unwrap();
    let email = (
        email_matcher(),
        Replacement::template("{}-{}@example.com", [words.clone(), words.clone()]).unwrap(),
    );
    let project = (
        Matcher::regex(r"Project [A-Z][a-z]+").unwrap(),
        Replacement::template("project-{}-{}", [words, Slot::digits(4)]).unwrap(),
    );
    let rules = Rules::new([email, project]);
    let gateway = gateway(
        transport,
        RedactionLayer::new(rules)
            .with_fallback(Replacement::marker("FALLBACK").unwrap())
            .with_replacement_map(),
        Protocol::ChatCompletions,
    );
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(br#"{"model":"gpt-5.6-sol","stream":true,"messages":[{"role":"user","content":"alice@corp.test, bob@corp.test, Project Nightjar"}]}"#)))
        .unwrap();
    let response = gateway.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let replacements = response.extensions().get::<ReplacementMap>().unwrap();
    assert_eq!(
        replacements.get("cedar-cedar@example.com"),
        Some("alice@corp.test")
    );
    assert!(replacements.entries().any(|(replacement, original)| {
        replacement.starts_with("{{FALLBACK_") && original == "bob@corp.test"
    }));
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        streamed_text(std::str::from_utf8(&body).unwrap()),
        "echo alice@corp.test, bob@corp.test, Project Nightjar"
    );
}

#[tokio::test]
async fn restores_complete_and_streamed_responses() {
    for (upstream_streams, client_streams, custom_template) in [
        (false, false, false),
        (true, true, false),
        (true, false, false),
        (true, true, true),
    ] {
        let (prefix, suffix, width) = if custom_template {
            (r#"<redacted value=""#, r#""/>"#, 12)
        } else {
            ("{{SECRET_", "}}", 8)
        };
        let transport = service_fn(move |request: Request<Body>| async move {
            let bytes = request.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            let replacement = body["messages"][1]["content"].as_str().unwrap();
            let generated = replacement
                .strip_prefix(prefix)
                .unwrap()
                .strip_suffix(suffix)
                .unwrap();
            assert_eq!(generated.len(), width);
            if custom_template {
                assert!(generated.bytes().all(|byte| byte.is_ascii_hexdigit()));
            } else {
                assert!(
                    generated
                        .bytes()
                        .all(|byte| byte.is_ascii_lowercase() || (b'2'..=b'7').contains(&byte))
                );
            }
            assert_eq!(body["messages"][0]["content"], replacement);
            assert!(!std::str::from_utf8(&bytes).unwrap().contains(SECRET));
            Ok::<_, mpx_tower::BoxError>(echo(replacement, upstream_streams))
        });
        let mask = if custom_template {
            Replacement::template(r#"<redacted value="{}"/>"#, [Slot::base16(12)]).unwrap()
        } else {
            replacement()
        };
        let layer = RedactionLayer::new(Rules::new([(Matcher::literal(SECRET), mask)]))
            .with_replacement_map();
        let gateway = gateway(transport, layer, Protocol::ChatCompletions);
        let request = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(json!({
                "model": "gpt-5.6-sol",
                "stream": client_streams,
                "messages": [{"role": "system", "content": SECRET}, {"role": "user", "content": SECRET}],
            }).to_string())))
            .unwrap();
        let response = gateway.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let replacements = response.extensions().get::<ReplacementMap>().unwrap();
        assert_eq!(replacements.len(), 1);
        assert_eq!(replacements.entries().next().unwrap().1, SECRET);
        let is_sse = response.headers()[header::CONTENT_TYPE] == "text/event-stream";
        assert_eq!(is_sse, client_streams);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = std::str::from_utf8(&bytes).unwrap();
        assert!(!body.contains(prefix));
        if client_streams {
            assert_eq!(streamed_text(body), format!("echo {SECRET}"));
            assert!(body.contains("[DONE]"), "{body}");
        } else {
            let value: Value = serde_json::from_str(body).unwrap();
            assert_eq!(value["id"], "echo");
            assert_eq!(
                value["choices"][0]["message"]["content"],
                format!("echo {SECRET}")
            );
        }
    }
}

#[tokio::test]
async fn restores_across_protocols_and_preserves_original_marker_text() {
    const MESSAGES_STREAM: &str =
        include_str!("../../mpx-codec/src/anthropic_messages/fixtures/stream.sse");
    let rules = Rules::new([(Matcher::literal(SECRET), replacement())]);
    let literal = Redactor::new(&rules).mask(SECRET).unwrap().into_owned();
    for (upstream_streams, client_streams) in [(false, false), (true, true), (true, false)] {
        let expected_literal = literal.clone();
        let transport = service_fn(move |request: Request<Body>| {
            let expected_literal = expected_literal.clone();
            async move {
                assert_eq!(request.uri().path(), "/v1/messages");
                let bytes = request.into_body().collect().await.unwrap().to_bytes();
                assert!(!std::str::from_utf8(&bytes).unwrap().contains(SECRET));
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                let marker = body["messages"][0]["content"][0]["text"].as_str().unwrap();
                assert!(marker.starts_with("{{SECRET_"));
                assert_ne!(marker, expected_literal);
                assert_eq!(body["messages"][1]["content"][0]["text"], expected_literal);
                let (content_type, payload) = if upstream_streams {
                    let (first, rest) = marker.split_at(10);
                    let mut payload = MESSAGES_STREAM
                        .replace("\"text\":\"Hi \"", &format!("\"text\":\"{first}\""))
                        .replace(
                            "\"text\":\"🦉\"",
                            &format!("\"text\":\"{rest} {expected_literal}\""),
                        );
                    payload.push('\n');
                    ("text/event-stream", payload)
                } else {
                    (
                        "application/json",
                        json!({
                            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
                            "content": [{"type": "text", "text": format!("{marker} {expected_literal}")}],
                            "stop_reason": "end_turn", "usage": {"input_tokens": 11, "output_tokens": 3}
                        })
                        .to_string(),
                    )
                };
                Ok::<_, mpx_tower::BoxError>(
                    Response::builder()
                        .header(header::CONTENT_TYPE, content_type)
                        .body(Full::new(Bytes::from(payload)))
                        .unwrap(),
                )
            }
        });
        let gateway = gateway(
            transport,
            RedactionLayer::new(rules.clone()),
            Protocol::Messages,
        );
        let request = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(
                json!({
                    "model": "claude-sonnet-4-8", "stream": client_streams, "max_completion_tokens": 100,
                    "messages": [{"role":"user", "content":SECRET}, {"role":"assistant", "content":literal}],
                })
                .to_string(),
            )))
            .unwrap();
        let response = gateway.oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        let expected = format!("{SECRET} {literal}");
        if client_streams {
            assert!(body.contains("[DONE]"), "{body}");
            assert_eq!(streamed_text(body), expected);
        } else {
            let response: Value = serde_json::from_str(body).unwrap();
            assert_eq!(response["choices"][0]["message"]["content"], expected);
        }
    }
}

#[tokio::test]
async fn embedded_messages_session_is_redacted_in_both_normalized_and_wire_fields() {
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let wire: Value = serde_json::from_slice(&bytes).unwrap();
        let id: Value =
            serde_json::from_str(wire["metadata"]["user_id"].as_str().unwrap()).unwrap();
        assert_eq!(id["session_id"], "masked");
        assert_eq!(id["device_id"], "kept");
        assert!(wire["metadata"].get("session_id").is_none());
        Ok::<_, mpx_tower::BoxError>(Response::new(Full::new(Bytes::from_static(
            br#"{"id":"r","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}"#,
        ))))
    });
    let rules = Rules::new([(Matcher::literal(SECRET), Replacement::mask("masked"))]);
    let service = gateway(transport, RedactionLayer::new(rules), Protocol::Messages);
    let input = json!({"model":"m","max_tokens":64,"messages":[{"role":"user","content":"hi"}],
        "metadata":{"user_id":r#"{"session_id":"Nightjar\u0020Project","device_id":"kept"}"#}});
    let request = Request::post("/v1/messages")
        .body(Full::new(Bytes::from(input.to_string())))
        .unwrap();
    let response = service.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn redacts_session_and_every_value_of_repeated_json_keys() {
    const INPUT: &str =
        r#"[{"Nightjar Project" : "Nightjar\u0020Project","Nightjar Project":"public"}]"#;
    const MASKED: &str = r#"[{"Nightjar Project" : "masked\"","Nightjar Project":"public"}]"#;
    for (index, input) in [
        json!({"model":"m","metadata":{"session_id":SECRET},"messages":[{"role":"user","content":"hi"}]}),
        json!({"model":"m","messages":[{"role":"user","content":INPUT}]}),
        json!({"model":"m","messages":[{"role":"user","content":"hi"},
            {"role":"assistant","tool_calls":[{"type":"function","id":"c",
                "function":{"name":"f","arguments":INPUT}}]},
            {"role":"tool","tool_call_id":"c","content":"ok"}]}),
    ].into_iter().enumerate() {
        for block in [true, false] {
            let transport = service_fn(move |request: Request<Body>| async move {
                assert!(!block, "blocked input reached transport");
                let bytes = request.into_body().collect().await.unwrap().to_bytes();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                match index {
                    0 => assert_eq!(body["metadata"]["session_id"], "masked\""),
                    1 => assert_eq!(body["messages"][0]["content"], MASKED),
                    _ => assert_eq!(body["messages"][1]["tool_calls"][0]["function"]["arguments"], MASKED),
                }
                Ok::<_, mpx_tower::BoxError>(echo("ok", false))
            });
            let replacement = if block { Replacement::block() } else { Replacement::mask("masked\"") };
            let rules = Rules::new([(Matcher::literal(SECRET), replacement)]);
            let gateway = gateway(transport, RedactionLayer::new(rules), Protocol::ChatCompletions);
            let request = Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from(input.to_string()))).unwrap();
            let response = gateway.oneshot(request).await.unwrap();
            assert_eq!(response.status(), if block { StatusCode::FORBIDDEN } else { StatusCode::OK }, "case {index}");
        }
    }
}

async fn blocked_dispatch(_: Request<Body>) -> Result<Response<Full<Bytes>>, mpx_tower::BoxError> {
    panic!("blocked requests must never dispatch")
}

#[tokio::test]
async fn sensitive_values_that_cannot_be_safely_rewritten_reject_dispatch() {
    const MATCH: &str = "private_value";
    let public = json!([{"role":"user","content":"hi"}]);
    for input in [
        json!({"model":"m","stop":[MATCH],"messages":public}),
        json!({"model":"m","messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"https://example.test/private_value"}}]}]}),
        json!({"model":"m","messages":public,"tools":[{"type":"function",
            "function":{"name":MATCH,"parameters":{"type":"object"}}}]}),
        json!({"model":"m","messages":[{"role":"user","content":"hi"},
            {"role":"assistant","tool_calls":[{"type":"function","id":"c",
                "function":{"name":MATCH,"arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"c","content":"ok"}]}),
    ] {
        for rule in [Replacement::block(), Replacement::mask("masked")] {
            let rules = Rules::new([(Matcher::literal(MATCH), rule)]);
            let transport = service_fn(blocked_dispatch);
            let gateway = gateway(
                transport,
                RedactionLayer::new(rules),
                Protocol::ChatCompletions,
            );
            let request = Request::post("/v1/chat/completions")
                .body(Full::new(Bytes::from(input.to_string())))
                .unwrap();
            let response = gateway.oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
            let body = response.into_body().collect().await.unwrap().to_bytes();
            assert!(!String::from_utf8_lossy(&body).contains(MATCH));
        }
    }
}

#[tokio::test]
async fn block_rule_returns_forbidden_before_dispatch() {
    let rules = Rules::new([(email_matcher(), Replacement::block())]);
    let gateway = gateway(
        service_fn(blocked_dispatch),
        RedactionLayer::new(rules),
        Protocol::ChatCompletions,
    );
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(
            br#"{"model":"gpt-5.6-sol","messages":[{"role":"user","content":"a@example.org"}]}"#,
        )))
        .unwrap();
    let response = gateway.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(error["error"]["code"], "redaction_blocked");
    assert_eq!(
        error["error"]["message"],
        "request blocked by a redaction rule"
    );
}

#[tokio::test]
async fn rejected_redaction_releases_inner_capacity() {
    use std::convert::Infallible;

    use futures_util::FutureExt as _;
    use mpx_model::{Message, ModelRequest, Role};
    use mpx_tower::ResponseBody;
    use tower::{Layer, Service, limit::ConcurrencyLimit};

    async fn unexpected_dispatch(
        _: Request<ModelRequest>,
    ) -> Result<Response<ResponseBody>, Infallible> {
        panic!("blocked requests must never dispatch");
    }

    let rules = Rules::new([(Matcher::literal(SECRET), Replacement::block())]);
    let mut service =
        RedactionLayer::new(rules).layer(ConcurrencyLimit::new(service_fn(unexpected_dispatch), 1));
    let mut sibling = service.clone();

    let request = Request::new(
        ModelRequest::builder()
            .model("gpt-5.6-sol")
            .messages(vec![Message::text(Role::User, SECRET)])
            .build(),
    );
    assert!(service.ready().await.unwrap().call(request).await.is_err());
    sibling
        .ready()
        .now_or_never()
        .expect("the rejected request released capacity")
        .unwrap();
    drop(service);
}

#[tokio::test]
async fn a_collision_is_rejected_before_dispatch_by_default() {
    async fn unexpected_dispatch(
        _: Request<Body>,
    ) -> Result<Response<Full<Bytes>>, mpx_tower::BoxError> {
        panic!("strict mode must reject a collision before dispatch");
    }

    let rules = Rules::new([(
        email_matcher(),
        Replacement::template("<{}>", [Slot::number(0..=0)]).unwrap(),
    )]);
    let gateway = gateway(
        service_fn(unexpected_dispatch),
        RedactionLayer::new(rules),
        Protocol::ChatCompletions,
    );
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(
            br#"{"model":"gpt-5.6-sol","messages":[{"role":"user","content":"a@example.org b@example.org"}]}"#,
        )))
        .unwrap();
    let response = gateway.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        error["error"]["message"],
        "could not use the redaction replacement from template \"<{}>\""
    );
    assert_eq!(error["error"]["code"], "redaction_replacement_unavailable");
}

#[tokio::test]
async fn a_candidate_present_in_another_field_uses_the_configured_literal_fallback() {
    let mask = Replacement::template("<{}>", [Slot::number(0..=0)]).unwrap();
    let rules = Rules::new([(email_matcher(), mask)]);
    let transport = service_fn(|request: Request<Body>| async move {
        let bytes = request.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let mask = body["messages"][0]["content"].as_str().unwrap();
        assert_eq!(mask, "[removed]");
        assert_eq!(body["messages"][1]["content"], r#"{"value":"<0>"}"#);
        Ok::<_, mpx_tower::BoxError>(echo(&format!("{mask} <0>"), false))
    });
    let gateway = gateway(
        transport,
        RedactionLayer::new(rules).with_fallback(Replacement::mask("[removed]")),
        Protocol::ChatCompletions,
    );
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(
            json!({
                "model": "gpt-5.6-sol",
                "messages": [
                    {"role": "user", "content": "a@example.org"},
                    {"role": "assistant", "content": r#"{"value":"<0>"}"#}
                ]
            })
            .to_string(),
        )))
        .unwrap();
    let response = gateway.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "echo [removed] <0>"
    );
}

#[tokio::test]
async fn rejects_an_alias_and_fallback_reserved_in_a_later_tool_result() {
    async fn unexpected_dispatch(
        _: Request<Body>,
    ) -> Result<Response<Full<Bytes>>, mpx_tower::BoxError> {
        panic!("a request with no available replacement must fail before dispatch");
    }

    let key = b"gateway-test-secret";
    let private = "private";
    let fallback = Replacement::marker("FALLBACK").unwrap();
    let fallback_rules = Rules::new([(Matcher::literal(private), fallback.clone())]);
    let marker = Redactor::new(&fallback_rules)
        .with_hmac_key(key)
        .mask(private)
        .unwrap()
        .into_owned();
    let escaped_fallback = marker.replacen('{', r"\u007b", 1);
    let history = format!(r#"{{"alias":"cedar","marker":"{escaped_fallback}"}}"#);
    let body = Bytes::from(
        json!({
            "model": "gpt-5.6-sol",
            "messages": [
                {"role": "user", "content": private},
                {"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call-1", "content": history}
            ]
        })
        .to_string(),
    );

    for (allow_fallback, rejected_template) in [(false, "{}"), (true, "{{FALLBACK_{}}}")] {
        let rules = Rules::new([(
            Matcher::literal(private),
            Replacement::template("{}", [Slot::literal("cedar")]).unwrap(),
        )]);
        let mut layer = RedactionLayer::new(rules).with_hmac_key(key);
        if allow_fallback {
            layer = layer.with_fallback(fallback.clone());
        }
        let gateway = gateway(
            service_fn(unexpected_dispatch),
            layer,
            Protocol::ChatCompletions,
        );
        let request = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(body.clone()))
            .unwrap();
        let response = gateway.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(error["error"]["code"], "redaction_replacement_unavailable");
        assert_eq!(
            error["error"]["message"],
            format!("could not use the redaction replacement from template {rejected_template:?}")
        );
    }
}

fn streamed_field(body: &str, pointer: &str) -> String {
    body.lines()
        .filter_map(|line| {
            let value: Value = serde_json::from_str(line.strip_prefix("data: ")?).ok()?;
            value.pointer(pointer)?.as_str().map(str::to_owned)
        })
        .collect()
}

fn streamed_text(body: &str) -> String {
    streamed_field(body, "/choices/0/delta/content")
}

fn streamed_tool_arguments(body: &str) -> String {
    streamed_field(body, "/choices/0/delta/tool_calls/0/function/arguments")
}

fn echo(replacement: &str, stream: bool) -> Response<Full<Bytes>> {
    let id = if stream { "stream" } else { "echo" };
    let complete = json!({
        "id": id, "object": "chat.completion", "created": 0, "model": "gpt-5.6-sol",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": format!("echo {replacement}")}, "finish_reason": "stop"}]
    }).to_string();
    if !stream {
        return Response::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(complete)))
            .unwrap();
    }
    // Provider comments carry no model semantics.
    let mut sse = ": ignored comment\n".to_owned();
    let (first, rest) = replacement.split_at(10);
    for (delta, reason) in [
        (
            json!({"role": "assistant", "content": format!("echo {first}")}),
            Value::Null,
        ),
        (json!({"content": rest}), Value::Null),
        (json!({}), json!("stop")),
    ] {
        let frame = json!({
            "id": "echo", "object": "chat.completion.chunk", "created": 0, "model": "gpt-5.6-sol",
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]
        });
        write!(sse, "data: {frame}\n\n").unwrap();
    }
    sse.push_str("data: [DONE]\n\n");
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Full::new(Bytes::from(sse)))
        .unwrap()
}

#[tokio::test]
async fn rejects_passthrough_before_dispatch() {
    async fn unexpected_dispatch(
        _: Request<Body>,
    ) -> Result<Response<Full<Bytes>>, mpx_tower::BoxError> {
        panic!("passthrough must be rejected before dispatch");
    }

    let transport = service_fn(unexpected_dispatch);
    let gateway = gateway(
        transport,
        RedactionLayer::new(Rules::new([])),
        Protocol::ChatCompletions,
    );
    let request = Request::post("/native")
        .extension(Endpoint::passthrough(Protocol::ChatCompletions))
        .body(Full::new(Bytes::from_static(b"native")))
        .unwrap();
    assert_eq!(
        gateway.clone().oneshot(request).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );
    let opaque = Request::post("/v1/chat/completions")
        .extension(mpx_tower::Passthrough)
        .body(Full::new(Bytes::from_static(b"native")))
        .unwrap();
    let response = gateway.oneshot(opaque).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        response.into_body().collect().await.unwrap().to_bytes(),
        "invalid request: redaction requires a normalized model endpoint"
    );
}
