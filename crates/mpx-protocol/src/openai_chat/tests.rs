use crate::test_transport::HttpTranslator as _;
use bytes::Bytes;
use serde_json::{Value, json};

use crate::test_support::{body, collect_body, request};
use crate::{
    ClientContext, ContentBlock, Extra, ModelResponse, ModelResponseBody, Operation, Protocol,
    Translator,
};

#[test]
fn chat_schema_retains_only_unmodeled_fields_and_reads_legacy_copies() {
    let translator = Translator::default();
    let response_format = json!({
        "type": "json_schema",
        "json_schema": {
            "schema": null,
            "name": "answer",
            "strict": true,
            "vendor": {"enabled": false}
        }
    });
    let decoded = translator
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({"model":"m", "messages": [], "response_format": response_format}),
        ))
        .unwrap();
    let format = decoded.body().output_format.as_ref().unwrap();
    assert_eq!(
        format.extra.as_ref().unwrap().field("json_schema"),
        Some(&json!({
            "vendor": {"enabled": false}
        }))
    );
    let mut normalized = serde_json::to_value(decoded.body()).unwrap();
    normalized["output_format"]["extra"]["fields"]["json_schema"] =
        response_format["json_schema"].clone();
    let restored: crate::ModelRequest = serde_json::from_value(normalized).unwrap();
    assert_eq!(&restored, decoded.body());
    let encoded = translator
        .encode_http_request(&decoded.map(|_| restored), Protocol::ChatCompletions)
        .unwrap();
    let encoded: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert_eq!(encoded["response_format"], response_format);
}

#[test]
fn chat_empty_tool_ids_are_stable_and_pair_results() {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({
                "model":"gpt-5.6-sol",
                "messages":[
                    {"role":"assistant","tool_calls":[{"id":"","type":"function","function":{"name":"bash","arguments":"{}"}}]},
                    {"role":"tool","tool_call_id":"","content":"done"}
                ]
            }),
        ))
        .expect("Chat request decodes");
    let call_id = match &decoded.body().messages[0].content[0] {
        ContentBlock::ToolCall { id, .. } => id.as_str().to_owned(),
        block => panic!("expected tool call, got {}", block.kind()),
    };
    let result_id = match &decoded.body().messages[1].content[0] {
        ContentBlock::ToolResult { call_id, .. } => call_id.as_str(),
        block => panic!("expected tool result, got {}", block.kind()),
    };
    assert_eq!(call_id, result_id);
    assert_eq!(call_id, "call_0_0");
}

#[test]
fn chat_stop_sequences_accept_both_shapes_and_encode_by_count() {
    let translator = Translator::default();
    for (stop, sequences, encoded_stop) in [
        (None, vec![], None),
        (Some(Value::Null), vec![], None),
        (Some(json!([])), vec![], None),
        (Some(json!("end")), vec!["end"], Some(json!("end"))),
        (Some(json!(["end"])), vec!["end"], Some(json!("end"))),
        (
            Some(json!(["end", "stop"])),
            vec!["end", "stop"],
            Some(json!(["end", "stop"])),
        ),
    ] {
        let mut wire = json!({
            "model":"m",
            "messages":[{"role":"user","content":"hello"}]
        });
        if let Some(stop) = stop {
            wire["stop"] = stop;
        }
        let decoded = translator
            .decode_http_request(request("/v1/chat/completions", &wire))
            .unwrap();
        assert_eq!(decoded.body().sampling.stop_sequences, sequences);

        let encoded = translator
            .encode_http_request(&decoded, Protocol::ChatCompletions)
            .unwrap();
        let output: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
        assert_eq!(output.get("stop"), encoded_stop.as_ref());
    }
}

#[test]
fn chat_rejects_max_tokens_even_when_null_escaped_or_paired_with_the_current_field() {
    let translator = Translator::default();
    for fields in [
        r#""max_tokens":800"#,
        r#""max_tokens":null"#,
        r#""max_\u0074okens":null"#,
        r#""max_tokens":800,"max_completion_tokens":1000"#,
    ] {
        let body = Bytes::from(format!(
            r#"{{"model":"gpt-5.6-sol","messages":[{{"role":"user","content":"Hello"}}],{fields}}}"#
        ));
        let raw = http::Request::post("/v1/chat/completions")
            .body(body)
            .unwrap();
        let result = translator.decode_http_request(raw);
        assert!(
            matches!(result, Err(crate::Error::InvalidRequest { message, .. })
            if message.contains("max_completion_tokens")),
            "{fields}"
        );
    }
}

#[test]
fn old_azure_deployment_route_is_not_chat() {
    let translator = Translator::default();
    for (uri, classification) in [
        (
            "/v1/chat/completions",
            Some((Protocol::ChatCompletions, Some(Operation::Generate))),
        ),
        (
            "/openai/deployments/my-model/chat/completions?api-version=2024-10-21",
            None,
        ),
    ] {
        let (parts, ()) = http::Request::post(uri).body(()).unwrap().into_parts();
        assert_eq!(translator.classify_request(&parts), classification, "{uri}");
    }
}

#[tokio::test]
async fn chat_response_extras_keep_their_wire_objects_after_serialization() {
    let translator = Translator::default();
    let wire = json!({
        "id":"c","model":"m","__mpx_chat_choice_extra":{"vendor":"top"},
        "choices":[{"index":0,"vendor":"choice",
                    "message":{"role":"assistant","content":"hi","vendor":"message"}}]
    });
    let decoded = translator
        .decode_response(
            http::Response::new(body(wire.to_string())),
            Protocol::ChatCompletions,
        )
        .await
        .unwrap();
    let ModelResponseBody::Complete(decoded) = decoded.into_body() else {
        panic!("expected complete response");
    };

    let serialized = serde_json::to_value(decoded).unwrap();
    let response: ModelResponse = serde_json::from_value(serialized).unwrap();
    let encoded = translator
        .encode_response(
            http::Response::new(ModelResponseBody::Complete(response)),
            &ClientContext::new(Protocol::ChatCompletions),
        )
        .await
        .unwrap();
    let output: Value = serde_json::from_slice(&collect_body(encoded.into_body()).await).unwrap();
    assert_eq!(output["choices"][0]["vendor"], "choice");
    assert_eq!(output["choices"][0]["message"]["vendor"], "message");
    assert_eq!(
        output["__mpx_chat_choice_extra"],
        wire["__mpx_chat_choice_extra"]
    );
}

#[test]
fn chat_rejects_retired_tool_fields() {
    let translator = Translator::default();
    for input in [
        json!({"model":"m","messages":[],"functions":[]}),
        json!({"model":"m","messages":[],"function_call":"auto"}),
        json!({"model":"m","messages":[{"role":"assistant","function_call":{"name":"lookup"}}]}),
        json!({"model":"m","messages":[{"role":"function","name":"lookup","content":"hi"}]}),
    ] {
        let decoded = translator.decode_http_request(request("/v1/chat/completions", &input));
        assert!(matches!(decoded, Err(crate::Error::InvalidRequest { .. })));
    }
}

#[tokio::test]
async fn flattened_request_extras_cannot_shadow_modeled_fields() {
    let translator = Translator::default();
    for (protocol, shadowed, unset) in [
        (Protocol::ChatCompletions, "messages", "stream"),
        (Protocol::GenerateContent, "contents", "systemInstruction"),
    ] {
        let mut fields = serde_json::Map::new();
        fields.insert(shadowed.to_owned(), json!("shadow"));
        fields.insert(unset.to_owned(), json!("shadow"));
        fields.insert("vendor_flag".to_owned(), json!(true));
        let request = crate::ModelRequest::builder()
            .model("m")
            .messages(vec![crate::Message::text(crate::Role::User, "hi")])
            .extra(Extra::from_fields(protocol, fields))
            .build();
        let request = http::Request::builder()
            .extension(crate::RequestContext::new(ClientContext::new(protocol)))
            .body(request)
            .unwrap();
        let encoded = translator.encode_http_request(&request, protocol).unwrap();
        let bytes = encoded.wire.into_body();
        let output: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(output[shadowed].is_array());
        assert!(output.get(unset).is_none());
        assert_eq!(output["vendor_flag"], true);
    }
}

#[test]
fn reencoding_chat_filters_retired_nested_extras_but_keeps_siblings() {
    let fields = json!({
        "max_tokens": 10,
        "reasoning": {"effort":"low"},
        "chat_template_kwargs": {"thinking":true,"enable_thinking":false,"vendor":"keep"},
        "extra_body": {"google":{"thinking_config":{"thinking_budget":0}},"vendor":"keep"}
    });
    let request = crate::ModelRequest::builder()
        .model("m")
        .messages(vec![crate::Message::text(crate::Role::User, "hi")])
        .extra(Extra::from_fields(
            Protocol::ChatCompletions,
            fields.as_object().unwrap().clone(),
        ))
        .build();
    let encoded = Translator::default()
        .encode_http_request(&http::Request::new(request), Protocol::ChatCompletions)
        .unwrap();
    let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert!(wire.get("max_tokens").is_none());
    assert!(wire.get("reasoning").is_none());
    assert_eq!(wire["chat_template_kwargs"], json!({"vendor":"keep"}));
    assert_eq!(wire["extra_body"], json!({"vendor":"keep"}));
}

#[tokio::test]
async fn response_messages_keep_only_message_level_extensions() {
    let translator = Translator::default();
    let wire = json!({
        "id":"c","model":"m","system_fingerprint":"fp",
        "choices":[{"index":0,"vendor":"choice",
                    "message":{"role":"assistant","content":"hi","vendor":"message"}}]
    });
    let decoded = translator
        .decode_response(
            http::Response::new(body(wire.to_string())),
            Protocol::ChatCompletions,
        )
        .await
        .unwrap();
    let ModelResponseBody::Complete(response) = decoded.into_body() else {
        panic!("expected complete response");
    };
    let extra = response
        .to_message()
        .extra
        .expect("message fields are kept");
    assert_eq!(extra.protocol, Protocol::ChatCompletions);
    assert!(extra.nested().is_empty());
    assert_eq!(
        Value::Object(extra.into_fields()),
        json!({"vendor":"message"})
    );

    // ModelResponse-level fields alone leave the message without extensions.
    let response = ModelResponse::builder()
        .id("r")
        .model("m")
        .extra(Extra::from_fields(
            Protocol::Interactions,
            serde_json::from_value::<serde_json::Map<String, Value>>(json!({
                "created":"2026-01-01T00:00:00Z"
            }))
            .unwrap(),
        ))
        .build();
    assert_eq!(response.to_message().extra, None);
}
