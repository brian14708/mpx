use ::http::{Method, Request, Response, StatusCode, header};
use bytes::Bytes;
use http_body_util::Full;
use mpx_protocol::{
    BlockDelta, ClientContext, ContentBlock, DiagnosticKind, Endpoint, ModelCatalog,
    ModelResponseBody, Operation, PreparedRequest, Protocol, ResponseAccumulator,
    RouteCapabilities, StopReason, StreamEvent, Support, TokenCount, TokenCountPolicy, Translator,
    prelude::*,
};
use serde_json::json;

use super::{body, collect_body, collect_json, request, sse_json};

#[tokio::test]
async fn standalone_replies_use_the_context_of_each_attempt() {
    let translator = Translator::default();
    let raw = request(
        "/v1/responses",
        &json!({
            "model": "client-model", "input": "hi",
            "tools": [{"type":"namespace","name":"weather","tools":[
                {"type":"function","name":"lookup","parameters":{"type":"object"}}
            ]}]
        }),
    );
    let mut decoded = translator.decode_request(raw).unwrap();
    decoded.body_mut().model = "upstream-model".into();
    let PreparedRequest { wire, reply: chat } = translator
        .encode_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    let outbound = wire.map(Full::new);
    assert_eq!(outbound.uri(), "/v1/chat/completions");
    let messages = translator
        .encode_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(messages.wire.uri(), "/v1/messages");
    assert_eq!(chat.client_context().request_model(), "client-model");
    assert_eq!(
        chat.upstream_endpoint().protocol(),
        Protocol::ChatCompletions
    );
    assert_eq!(
        messages.reply.upstream_endpoint().protocol(),
        Protocol::Messages
    );

    let chat_response = || {
        Response::new(Full::new(Bytes::from_static(
            br#"{"id":"c","model":"upstream-model","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather__lookup","arguments":"{}"}}]}}]}"#,
        )))
    };
    let response = chat.decode(chat_response()).await.unwrap();
    let staged = collect_json(chat.encode(response).await.unwrap().into_body()).await;
    let translated = collect_json(chat.translate(chat_response()).await.unwrap().into_body()).await;
    assert_eq!(staged, translated);
    assert_eq!(translated["output"][0]["name"], "lookup");
    assert_eq!(translated["output"][0]["namespace"], "weather");

    let mut response = messages
        .reply
        .decode(Response::new(Full::new(Bytes::from_static(
            br#"{"id":"msg_1","model":"upstream-model","content":[{"type":"text","text":"before"}],"stop_reason":"end_turn"}"#,
        ))))
        .await
        .unwrap();
    let ModelResponseBody::Complete(body) = response.body_mut() else {
        panic!("expected a complete response");
    };
    body.content = vec![ContentBlock::text("edited")];
    let outgoing = messages.reply.encode(response).await.unwrap();
    assert_eq!(
        collect_json(outgoing.into_body()).await["output"][0]["content"][0]["text"],
        "edited"
    );

    let error = Response::builder()
        .status(StatusCode::TOO_MANY_REQUESTS)
        .body(Full::new(Bytes::from_static(
            br#"{"error":{"type":"rate_limit_error","message":"wait"}}"#,
        )))
        .unwrap();
    let error = messages.reply.decode(error).await.unwrap();
    assert!(matches!(error.body(), ModelResponseBody::Error(_)));
    assert_eq!(
        messages.reply.encode(error).await.unwrap().status(),
        StatusCode::TOO_MANY_REQUESTS
    );
}

#[tokio::test]
async fn endpoints_round_trip_the_operation_and_native_target() {
    let translator = Translator::default();
    let count = request(
        "/v1/messages/count_tokens",
        &json!({"model":"m","messages":[{"role":"user","content":"hi"}]}),
    );
    let (mut parts, body) = count.into_parts();
    let endpoint = translator.detect(&parts).unwrap();
    assert_eq!(endpoint.operation(), &Operation::CountTokens);
    assert!(endpoint.is_count_tokens());
    assert!(!endpoint.is_native());
    let restored: Endpoint =
        serde_json::from_value(serde_json::to_value(&endpoint).unwrap()).unwrap();
    assert_eq!(restored, endpoint);
    parts.extensions.insert(restored);
    let count = translator
        .decode_request(Request::from_parts(parts, body))
        .unwrap();
    let prepared = translator
        .encode_request(&count, Protocol::Messages)
        .unwrap();
    assert_eq!(prepared.wire.uri(), "/v1/messages/count_tokens");

    let target = Endpoint::passthrough(
        Protocol::Messages,
        Method::PUT,
        "/files/one?x=y".parse().unwrap(),
    )
    .unwrap();
    let restored: Endpoint =
        serde_json::from_value(serde_json::to_value(&target).unwrap()).unwrap();
    assert_eq!(target, restored);
    assert!(restored.is_native());
    let raw = Request::post("/alias")
        .extension(restored)
        .body(Bytes::from_static(b"blob"))
        .unwrap();
    let decoded = translator.decode_request(raw).unwrap();
    let prepared = translator
        .encode_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(prepared.wire.method(), Method::PUT);
    assert_eq!(prepared.wire.uri(), "/files/one?x=y");
    assert_eq!(*prepared.wire.body(), "blob");
    let wire = prepared
        .reply
        .translate(Response::new(Full::new(Bytes::from_static(b"native"))))
        .await
        .unwrap();
    assert_eq!(collect_body(wire.into_body()).await, "native");

    for protocol in [Protocol::Messages, Protocol::Passthrough] {
        let default = Endpoint::from(protocol);
        let mut legacy = serde_json::to_value(&default).unwrap();
        legacy.as_object_mut().unwrap().remove("operation");
        assert_eq!(serde_json::from_value::<Endpoint>(legacy).unwrap(), default);
        assert_eq!(
            serde_json::from_value::<Endpoint>(serde_json::to_value(&default).unwrap()).unwrap(),
            default
        );
    }

    let local = translator
        .decode_request(Request::get("/v1/models").body(Bytes::new()).unwrap())
        .unwrap();
    let operation = local.context().unwrap().endpoint().unwrap().operation();
    assert_eq!(*operation, Operation::ListModels);
    assert!(operation.is_local());
    assert!(matches!(
        translator.encode_request(&local, Protocol::Messages),
        Err(mpx_protocol::Error::InvalidRequest { .. })
    ));
}

#[test]
fn interaction_resource_validation_yields_to_configured_routes() {
    let translator = Translator::default();
    let cursor_path = "/v1beta/interactions/int1?last_event_id=e%2F1";
    for request in [
        Request::get(cursor_path).body(Bytes::new()).unwrap(),
        Request::get("/v1beta/interactions/%2E%2E")
            .body(Bytes::new())
            .unwrap(),
        Request::post("/v1/interactions/int1/cancel")
            .body(Bytes::from_static(b"{}"))
            .unwrap(),
    ] {
        assert!(matches!(
            translator.decode_request(request),
            Err(mpx_protocol::Error::InvalidRequest {
                protocol: Protocol::Interactions,
                ..
            })
        ));
    }

    let translator = Translator::builder()
        .routes(vec![mpx_protocol::Route::alias(
            "/v1beta/interactions/{id}",
            Protocol::Passthrough,
        )])
        .build();
    let decoded = translator
        .decode_request(
            Request::get(cursor_path)
                .body(Bytes::from_static(b"blob"))
                .unwrap(),
        )
        .unwrap();
    let encoded = translator
        .encode_request(&decoded, Protocol::Messages)
        .unwrap();
    assert_eq!(encoded.wire.uri(), cursor_path);
    assert_eq!(*encoded.wire.body(), "blob");
}

#[test]
fn endpoints_reject_invalid_operations_and_native_paths() {
    for (protocol, operation) in [
        (Protocol::Passthrough, Operation::Generate),
        (
            Protocol::ChatCompletions,
            Operation::GetResponse {
                id: "resp".to_owned(),
            },
        ),
        (
            Protocol::Messages,
            Operation::Passthrough {
                target: Some(mpx_protocol::NativeRoute {
                    method: Method::POST,
                    path: http::uri::PathAndQuery::from_static("*"),
                }),
            },
        ),
    ] {
        let mut serialized = serde_json::to_value(Endpoint::from(protocol)).unwrap();
        serialized["operation"] = serde_json::to_value(&operation).unwrap();
        assert!(Endpoint::from(protocol).with_operation(operation).is_err());
        assert!(serde_json::from_value::<Endpoint>(serialized).is_err());
    }
}

#[tokio::test]
async fn token_counting_respects_route_policy_and_preserves_numeric_wire_shape() {
    let exact_only = Translator::default();
    let estimator = Translator::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
        .build();
    let decoded = exact_only
        .decode_request(request(
            "/v1/messages/count_tokens",
            &json!({"model":"m","messages":[{"role":"user","content":"hi"}]}),
        ))
        .unwrap();
    assert!(
        exact_only
            .local_token_count(&decoded, Protocol::ChatCompletions)
            .is_err()
    );
    assert!(
        exact_only
            .encode_request(&decoded, Protocol::ChatCompletions)
            .is_err()
    );
    let exact = exact_only
        .encode_request(&decoded, Protocol::Messages)
        .unwrap()
        .reply;
    let response = exact
        .decode(Response::new(Full::new(Bytes::from_static(
            br#"{"input_tokens":7}"#,
        ))))
        .await
        .unwrap();
    assert!(matches!(
        response.body(),
        ModelResponseBody::TokenCount(TokenCount::Exact(7))
    ));
    assert_eq!(
        collect_json(exact.encode(response).await.unwrap().into_body()).await,
        json!({"input_tokens":7})
    );

    let response = estimator
        .local_token_count(&decoded, Protocol::ChatCompletions)
        .unwrap()
        .unwrap();
    let ModelResponseBody::TokenCount(TokenCount::Estimated(count)) = response.body() else {
        panic!("expected an estimated token count");
    };
    let count = *count;
    assert!(
        decoded
            .context()
            .unwrap()
            .diagnostics()
            .entries()
            .iter()
            .any(|entry| entry.kind == DiagnosticKind::Approximated)
    );
    let encoded = estimator
        .encode_response(
            response,
            decoded.context().unwrap().client_context().unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        collect_json(encoded.into_body()).await,
        json!({"input_tokens": count})
    );
}

#[test]
fn route_manifest_selects_or_disables_token_counting() {
    let estimator = Translator::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
        .build();
    let mut decoded = estimator
        .decode_request(request(
            "/v1/messages/count_tokens",
            &json!({"model":"m","messages":[{"role":"user","content":"hi"}]}),
        ))
        .unwrap();
    decoded
        .context_mut()
        .set_route_capabilities(Some(RouteCapabilities::default()));
    assert!(
        estimator
            .local_token_count(&decoded, Protocol::ChatCompletions)
            .is_err()
    );
    assert!(
        estimator
            .encode_request(&decoded, Protocol::Messages)
            .is_err()
    );
    decoded.context_mut().set_route_capabilities(Some(
        RouteCapabilities::builder()
            .token_count(Support::Native)
            .build(),
    ));
    assert!(
        estimator
            .local_token_count(&decoded, Protocol::ChatCompletions)
            .is_err()
    );
    assert!(
        estimator
            .encode_request(&decoded, Protocol::Messages)
            .is_ok()
    );
    decoded.context_mut().set_route_capabilities(Some(
        RouteCapabilities::builder()
            .token_count(Support::Translated)
            .build(),
    ));
    assert!(
        estimator
            .encode_request(&decoded, Protocol::Messages)
            .is_err()
    );
    assert!(
        estimator
            .local_token_count(&decoded, Protocol::Messages)
            .unwrap()
            .is_some()
    );
}

#[tokio::test]
async fn snapshot_replay_yields_to_stream_edits_for_both_client_formats() {
    let translator = Translator::builder()
        .internal_stream_snapshots(true)
        .build();
    let complete = Bytes::from_static(br#"{"id":"c","model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"before"}}]}"#);
    let endpoint = Endpoint::from(Protocol::ChatCompletions).with_stream(true);
    let stream_client = ClientContext::new(endpoint);
    let normalized = translator
        .decode_response(
            Response::new(Full::new(complete.clone())),
            Protocol::ChatCompletions,
        )
        .await
        .unwrap();
    let outgoing = translator
        .encode_response(normalized, &stream_client)
        .await
        .unwrap();
    let stream = collect_body(outgoing.into_body()).await;
    let upstream = || {
        Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Full::new(stream.clone()))
            .unwrap()
    };

    for streaming in [false, true] {
        let request = translator
            .decode_request(request(
                "/v1/chat/completions",
                &json!({
                    "model":"m","messages":[{"role":"user","content":"hi"}],"stream":streaming
                }),
            ))
            .unwrap();
        let prepared = translator
            .encode_request(&request, Protocol::ChatCompletions)
            .unwrap();
        if !streaming {
            let replayed = prepared.reply.translate(upstream()).await.unwrap();
            assert_eq!(collect_body(replayed.into_body()).await, complete);
        }
        let mut response = prepared.reply.decode(upstream()).await.unwrap();
        let ModelResponseBody::Stream(events) = response.body_mut() else {
            panic!("expected SSE events");
        };
        *events = std::mem::take(events).map(|mut event| {
            if let StreamEvent::BlockDelta {
                delta: BlockDelta::Text(text),
                ..
            } = &mut event
            {
                *text = "edited".into();
            }
            event
        });
        let response = prepared.reply.encode(response).await.unwrap();
        if streaming {
            let frames = sse_json(&collect_body(response.into_body()).await).await;
            assert!(
                frames
                    .iter()
                    .any(|frame| frame["choices"][0]["delta"]["content"] == "edited")
            );
        } else {
            let wire = collect_json(response.into_body()).await;
            assert_eq!(wire["choices"][0]["message"]["content"], "edited");
        }
    }
}

#[tokio::test]
async fn tool_use_stops_without_tool_calls_become_end_turn() {
    let payload = br#"{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"tool_calls"}]}"#;
    let decoded = Translator::default()
        .decode_response(
            Response::new(body(Bytes::from_static(payload))),
            Protocol::ChatCompletions,
        )
        .await
        .unwrap();
    let ModelResponseBody::Complete(response) = decoded.into_body() else {
        panic!("expected a complete response");
    };
    assert_eq!(response.stop_reason, StopReason::EndTurn);

    let mut accumulator = ResponseAccumulator::new();
    accumulator.push(StreamEvent::MessageStop {
        stop_reason: StopReason::ToolUse,
    });
    assert_eq!(accumulator.finish().stop_reason, StopReason::EndTurn);
}

#[tokio::test]
async fn internal_stream_snapshots_are_opt_in() {
    const CHAT_RESPONSE: &[u8] = br#"{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
    const SNAPSHOT_PREFIX: &[u8] = b": mpx-buffered-response-v1 ";
    let protocol = Protocol::ChatCompletions;
    let default = Translator::default();
    let trusted = Translator::builder()
        .internal_stream_snapshots(true)
        .build();
    let stream_reply = async |translator: &Translator| {
        let upstream = Response::new(body(Bytes::from_static(CHAT_RESPONSE)));
        let decoded = translator
            .decode_response(upstream, protocol)
            .await
            .unwrap();
        let client = ClientContext::new(Endpoint::from(protocol).with_stream(true));
        let streamed = translator.encode_response(decoded, &client).await.unwrap();
        collect_body(streamed.into_body()).await
    };

    assert!(!stream_reply(&default).await.starts_with(SNAPSHOT_PREFIX));
    let streamed = stream_reply(&trusted).await;
    assert!(streamed.starts_with(SNAPSHOT_PREFIX));
    // Give the events a different ID so the two replay paths are distinguishable.
    let with_stream_id = std::str::from_utf8(&streamed)
        .unwrap()
        .replace(r#""id":"c""#, r#""id":"stream-id""#);
    for (translator, expected_id) in [(&default, "stream-id"), (&trusted, "c")] {
        let upstream = Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(body(with_stream_id.clone()))
            .unwrap();
        let decoded = translator
            .decode_response(upstream, protocol)
            .await
            .unwrap();
        let buffered = translator
            .encode_response(decoded, &ClientContext::new(protocol))
            .await
            .unwrap();
        let bytes = collect_body(buffered.into_body()).await;
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["id"], expected_id);
        assert_eq!(value["choices"][0]["message"]["content"], "ok");
        if expected_id == "c" {
            assert_eq!(bytes, CHAT_RESPONSE);
        }
    }
}

fn catalog_request(path: &str, headers: &[(&str, &str)]) -> Request<()> {
    let mut builder = Request::get(path);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let mut request = builder.body(()).unwrap();
    request.extensions_mut().insert(ModelCatalog(vec![
        json!({"id":"alpha","object":"model","created":1_700_000_000,"owned_by":"x"}),
        json!({"id":"beta","object":"model","created":0,"owned_by":"x"}),
    ]));
    request
}

#[tokio::test]
async fn model_discovery_uses_the_client_protocol_shape() {
    let translator = Translator::default();
    let catalog = |path, headers: &[(&str, &str)]| {
        let (parts, ()) = catalog_request(path, headers).into_parts();
        translator
            .detect(&parts)
            .unwrap()
            .local_response(&parts, None, &translator)
            .unwrap()
            .unwrap()
            .into_body()
    };
    let anthropic = collect_json(catalog(
        "/v1/models",
        &[("anthropic-version", "2023-06-01")],
    ))
    .await;
    assert_eq!(
        anthropic,
        json!({"data":[
            {"type":"model","id":"alpha","display_name":"alpha","created_at":"2023-11-14T22:13:20Z"},
            {"type":"model","id":"beta","display_name":"beta","created_at":"1970-01-01T00:00:00Z"}],
            "has_more":false,"first_id":"alpha","last_id":"beta"})
    );
    let single = collect_json(catalog("/v1/models/beta", &[("x-api-key", "k")])).await;
    assert_eq!(single["type"], "model");
    assert_eq!(single["id"], "beta");

    let gemini = collect_json(catalog("/v1beta/models", &[])).await;
    assert_eq!(gemini["models"][0]["name"], "models/alpha");
    assert_eq!(gemini["models"][1]["name"], "models/beta");
    let model = collect_json(catalog("/v1beta/models/alpha", &[])).await;
    assert_eq!(model["name"], "models/alpha");

    let openai = collect_json(catalog("/v1/models", &[])).await;
    assert_eq!(openai["object"], "list");
    assert_eq!(openai["data"][0]["id"], "alpha");
}

#[test]
fn responses_replay_never_keeps_edited_leading_system_items() {
    let translator = Translator::default();
    let mut decoded = translator
        .decode_request(request(
            "/v1/responses",
            &json!({
                "model": "m",
                "input": [
                    {"type": "message", "role": "system", "content": "secret A"},
                    {"type": "message", "role": "user", "content": "hi"}
                ]
            }),
        ))
        .expect("request decodes");
    // Edit every text the way redaction does, wherever the decoder put it.
    decoded.body_mut().visit_blocks_mut(&mut |block| {
        if let ContentBlock::Text { text, .. } = block {
            *text = text.replace("secret", "masked");
        }
    });
    let encoded = translator
        .encode_request(&decoded, Protocol::Responses)
        .expect("request encodes");
    let body = String::from_utf8(encoded.wire.into_body().to_vec()).expect("utf-8");
    assert!(
        !body.contains("secret A"),
        "edited system text leaked: {body}"
    );
}

#[test]
fn replay_never_keeps_edited_system_text_for_any_protocol() {
    let cases = [
        (
            "/v1/chat/completions",
            Protocol::ChatCompletions,
            json!({"model":"m","messages":[
                {"role":"system","content":"secret A"},
                {"role":"developer","content":"secret B"},
                {"role":"user","content":"hi"}]}),
        ),
        (
            "/v1/messages",
            Protocol::Messages,
            json!({"model":"m","max_tokens":8,"system":"secret A",
                "messages":[{"role":"user","content":"hi"}]}),
        ),
        (
            "/v1/responses",
            Protocol::Responses,
            json!({"model":"m","instructions":"secret A","input":[
                {"type":"message","role":"developer","content":"secret B"},
                {"type":"message","role":"user","content":"hi"}]}),
        ),
        (
            "/v1beta/models/m:generateContent",
            Protocol::GenerateContent,
            json!({"systemInstruction":{"parts":[{"text":"secret A"}]},
                "contents":[{"role":"user","parts":[{"text":"hi"}]}]}),
        ),
    ];
    let translator = Translator::default();
    for (path, protocol, input) in cases {
        let mut decoded = translator
            .decode_request(request(path, &input))
            .expect("request decodes");
        decoded.body_mut().visit_blocks_mut(&mut |block| {
            if let ContentBlock::Text { text, .. } = block {
                *text = text.replace("secret", "masked");
            }
        });
        let encoded = translator
            .encode_request(&decoded, protocol)
            .expect("request encodes");
        let body = String::from_utf8(encoded.wire.into_body().to_vec()).expect("utf-8");
        assert!(
            !body.contains("secret"),
            "{protocol}: edited text leaked: {body}"
        );
    }
}

#[test]
fn tool_results_cannot_nest_tool_exchanges() {
    let translator = Translator::default();
    let mut decoded = translator
        .decode_request(request(
            "/v1/messages",
            &json!({"model":"m","max_tokens":8,"messages":[
                {"role":"assistant","content":[
                    {"type":"tool_use","id":"t1","name":"f","input":{}}]},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}),
        ))
        .expect("request decodes");
    decoded.body_mut().visit_blocks_mut(&mut |block| {
        if let ContentBlock::ToolResult { content, .. } = block {
            content.push(ContentBlock::tool_call("t2", "f", "{}"));
        }
    });
    let error = translator
        .encode_request(&decoded, Protocol::ChatCompletions)
        .expect_err("nested tool call is rejected");
    assert!(error.to_string().contains("nested tool_call"), "{error}");
}

#[test]
fn wire_shape_markers_are_not_reported_as_dropped_fields() {
    let translator = Translator::default();
    let decoded = translator
        .decode_request(request(
            "/v1/chat/completions",
            &json!({"model":"m","max_completion_tokens":8,"stream":true,
                "stream_options":{"include_usage":true},
                "messages":[{"role":"user","content":"hi"}]}),
        ))
        .expect("request decodes");
    translator
        .encode_request(&decoded, Protocol::Messages)
        .expect("request encodes");
    let dropped: Vec<_> = decoded
        .context()
        .unwrap()
        .diagnostics()
        .entries()
        .into_iter()
        .filter(|diagnostic| diagnostic.kind == DiagnosticKind::Dropped)
        .collect();
    assert!(dropped.is_empty(), "{dropped:?}");
}
