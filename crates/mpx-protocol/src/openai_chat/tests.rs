use serde_json::{Value, json};

use crate::test_support::{body, collect_body, request};
use crate::{
    ClientContext, ContentBlock, Extra, ModelResponse, ModelResponseBody, Protocol, Translator,
};

#[test]
fn chat_empty_tool_ids_are_stable_and_pair_results() {
    let translator = Translator::default();
    let decoded = translator
        .decode_request(request(
            "/v1/chat/completions",
            &json!({
                "model":"gpt-5",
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

#[tokio::test]
async fn chat_retains_legacy_or_modern_token_limit_field() {
    let translator = Translator::default();
    for (legacy, modern) in [
        (None, Some(1000)),
        (Some(800), None),
        (Some(800), Some(1000)),
    ] {
        let mut input = json!({
            "model":"o3",
            "messages":[{"role":"user","content":"Hello"}]
        });
        if let Some(limit) = legacy {
            input["max_tokens"] = json!(limit);
        }
        if let Some(limit) = modern {
            input["max_completion_tokens"] = json!(limit);
        }
        let decoded = translator
            .decode_request(request("/v1/chat/completions", &input))
            .expect("Chat request decodes");
        assert_eq!(decoded.body().sampling.max_output_tokens, modern.or(legacy));
        let encoded = translator
            .encode_request(&decoded, Protocol::ChatCompletions)
            .expect("Chat request encodes");
        let wire: Value =
            serde_json::from_slice(&encoded.wire.into_body()).expect("encoded request is JSON");
        assert_eq!(wire, input);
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
    // Current shape, then the `chat_response` and internal-key shapes of
    // earlier releases.
    for shape in 0..3 {
        let mut serialized = serialized.clone();
        let legacy = shape == 2;
        if shape > 0 {
            let extra = serialized["extra"].as_object_mut().unwrap();
            let nested = extra.remove("nested").unwrap();
            if legacy {
                let fields = extra.get_mut("fields").unwrap().as_object_mut().unwrap();
                fields.insert(
                    "__mpx_chat_message_extra".to_owned(),
                    nested["message"].clone(),
                );
                fields.insert(
                    "__mpx_chat_choice_extra".to_owned(),
                    nested["choice"].clone(),
                );
            } else {
                extra.insert("chat_response".to_owned(), nested);
            }
        }
        let response: ModelResponse = serde_json::from_value(serialized.clone()).unwrap();
        let encoded = translator
            .encode_response(
                http::Response::new(ModelResponseBody::Complete(response)),
                &ClientContext::new(Protocol::ChatCompletions),
            )
            .await
            .unwrap();
        let output: Value =
            serde_json::from_slice(&collect_body(encoded.into_body()).await).unwrap();
        assert_eq!(output["choices"][0]["vendor"], "choice");
        assert_eq!(output["choices"][0]["message"]["vendor"], "message");
        assert_eq!(
            output["__mpx_chat_choice_extra"],
            if legacy {
                Value::Null
            } else {
                wire["__mpx_chat_choice_extra"].clone()
            }
        );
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
            .extra(Extra::with_fields(protocol, fields))
            .build();
        let request = http::Request::builder()
            .extension(crate::RequestContext::new(ClientContext::new(protocol)))
            .body(request)
            .unwrap();
        let encoded = translator.encode_request(&request, protocol).unwrap();
        let bytes = encoded.wire.into_body();
        let output: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(output[shadowed].is_array());
        assert!(output.get(unset).is_none());
        assert_eq!(output["vendor_flag"], true);
    }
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
    assert_eq!(Value::Object(extra.fields), json!({"vendor":"message"}));
    assert!(extra.nested.is_empty());

    // ModelResponse-level fields alone leave the message without extensions.
    let response = ModelResponse::builder()
        .id("r")
        .model("m")
        .extra(Extra::with_fields(
            Protocol::Interactions,
            serde_json::from_value(json!({"created":"2026-01-01T00:00:00Z"})).unwrap(),
        ))
        .build();
    assert_eq!(response.to_message().extra, None);
}
