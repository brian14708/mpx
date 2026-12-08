use bytes::Bytes;
use mpx_protocol::{
    Error, Extra, Message, ModelCapabilities, ModelRequest, Protocol, ReasoningLevels, Role,
    Translator,
};
use mpx_tower::transport::HttpTranslator as _;
use proptest::prelude::*;
use serde_json::{Value, json};

use super::{request, sse_data, transcode_sse};

fn payload(
    translator: &Translator,
    request: &::http::Request<ModelRequest>,
    protocol: Protocol,
) -> Value {
    let prepared = translator.encode_http_request(request, protocol).unwrap();
    serde_json::from_slice(prepared.wire.body()).unwrap()
}

proptest! {
    #[test]
    fn edited_chat_requests_round_trip_normalized_text_and_keep_extensions(
        prompt in ".{1,60}", model in "[a-z][a-z0-9-]{1,30}",
        limit in 1..100_000u32, extension in any::<u64>(),
    ) {
        let translator = Translator::default();
        let input = json!({
            "model": "client", "max_completion_tokens": limit, "vendor_field": extension,
            "messages": [{"role": "user", "content": prompt}],
        });
        let mut decoded = translator.decode_http_request(request("/v1/chat/completions", &input)).unwrap();
        decoded.body_mut().model.clone_from(&model);
        let wire = payload(&translator, &decoded, Protocol::ChatCompletions);
        prop_assert_eq!(&wire["model"], &json!(model));
        prop_assert_eq!(&wire["max_completion_tokens"], &json!(limit));
        prop_assert!(wire.get("max_tokens").is_none());
        prop_assert_eq!(&wire["vendor_field"], &json!(extension));

        let round_trip = translator.decode_http_request(request("/v1/chat/completions", &wire)).unwrap();
        prop_assert_eq!(&round_trip.body().messages, &decoded.body().messages);
        prop_assert_eq!(round_trip.body().sampling.max_output_tokens, Some(limit));
    }

    #[test]
    fn chat_extensions_cannot_shadow_modeled_request_fields(
        prompt in ".{1,40}", shadow in ".{1,40}", extension in any::<bool>(),
    ) {
        let translator = Translator::default();
        let model = ModelRequest::builder()
            .model("target")
            .messages(vec![Message::text(Role::User, &prompt)])
            .extra(Extra::from_fields(
                Protocol::ChatCompletions,
                [
                    ("model", json!(shadow)),
                    ("messages", json!(shadow)),
                    ("stream", json!(true)),
                    ("vendor", json!(extension)),
                ],
            ))
            .build();
        let wire = payload(&translator, &::http::Request::new(model), Protocol::ChatCompletions);
        prop_assert_eq!(&wire["model"], &json!("target"));
        prop_assert_eq!(&wire["messages"][0]["content"], &json!(prompt));
        prop_assert!(wire.get("stream").is_none());
        prop_assert_eq!(&wire["vendor"], &json!(extension));
    }

    #[test]
    fn tool_ids_and_tool_schema_survive_translation(
        suffix in "[a-z0-9]{1,16}", property in "[a-z]{1,12}", return_value in any::<i64>(),
    ) {
        let translator = Translator::default();
        let id = format!("call_{suffix}");
        let schema = json!({
            "type":"object", "properties":{(property.as_str()):{"type":["string","null"]}},
            "required":[property], "additionalProperties":false
        });
        let input = json!({
            "model":"target", "tools":[{"type":"function","function":{"name":"lookup","parameters":schema}}],
            "messages":[
                {"role":"user","content":"Look this up"},
                {"role":"assistant","tool_calls":[{"type":"function","id":id,
                    "function":{"name":"lookup","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":id,"content":return_value.to_string()},
            ],
        });
        let decoded = translator.decode_http_request(request("/v1/chat/completions", &input)).unwrap();
        let wire = payload(&translator, &decoded, Protocol::Responses);
        prop_assert_eq!(&wire["tools"][0]["parameters"], &schema);
        for item in ["function_call", "function_call_output"] {
            let wire_item = wire["input"].as_array().unwrap().iter().find(|value| value["type"] == item);
            prop_assert_eq!(wire_item.map(|value| &value["call_id"]), Some(&json!(id)));
        }

        let gemini = payload(&translator, &decoded, Protocol::GenerateContent);
        prop_assert_eq!(&gemini["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"], &schema);
        prop_assert_eq!(&gemini["contents"][1]["parts"][0]["functionCall"]["id"], &json!(id));
        prop_assert_eq!(&gemini["contents"][2]["parts"][0]["functionResponse"]["id"], &json!(id));
    }

    #[test]
    fn retired_chat_request_fields_are_rejected(
        field in prop::sample::select(vec!["functions", "function_call", "user", "max_tokens", "reasoning", "thinking", "output_config", "enable_thinking", "thinking_config"]),
        value in prop_oneof![any::<bool>().prop_map(Value::Bool), ".{0,24}".prop_map(Value::String), Just(Value::Null)],
    ) {
        let translator = Translator::default();
        let input = json!({"model":"target","messages":[{"role":"user","content":"hi"}],(field):value});
        let decoded = translator.decode_http_request(request("/v1/chat/completions", &input));
        prop_assert!(matches!(decoded, Err(Error::InvalidRequest { .. })), "accepted {}", field);
    }

    #[test]
    fn translated_stream_has_one_terminal_event_and_preserves_text(parts in prop::collection::vec(".{1,20}", 1..8)) {
        let translator = Translator::default();
        let mut frames = parts.iter().map(|part| json!({
            "object":"chat.completion.chunk", "id":"test", "model":"target",
            "choices":[{"index":0,"delta":{"content":part},"finish_reason":null}]
        })).collect::<Vec<_>>();
        frames.push(json!({
            "object":"chat.completion.chunk", "id":"test", "model":"target",
            "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]
        }));
        let source = super::sse_frames(&frames) + "data: [DONE]\n\n";
        let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let bytes = runtime.block_on(transcode_sse(&translator, Protocol::ChatCompletions, Protocol::Responses, source, true));
        let events = runtime.block_on(sse_data(&bytes)).into_iter()
            .map(|data| serde_json::from_str::<Value>(&data).unwrap()).collect::<Vec<_>>();
        let completed = events.iter().filter(|event| event["type"] == "response.completed").count();
        prop_assert_eq!(completed, 1);
        prop_assert_eq!(&events.last().unwrap()["type"], &json!("response.completed"));
        let text: String = events.iter().filter(|event| event["type"] == "response.output_text.delta")
            .map(|event| event["delta"].as_str().unwrap()).collect();
        prop_assert_eq!(text, parts.concat());
    }
}

#[test]
fn current_chat_requests_round_trip_semantically() {
    let translator = Translator::default();
    let input = Bytes::from_static(
        br#"{ "model":"alias", "messages":[{"role":"user","content":"hi"}], "max_completion_tokens":32, "reasoning_effort":"low" }"#,
    );
    let raw = ::http::Request::post("/v1/chat/completions")
        .body(input.clone())
        .unwrap();
    let decoded = translator.decode_http_request(raw).unwrap();
    assert_eq!(decoded.body().sampling.max_output_tokens, Some(32));
    let replay = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(replay.wire.body()).unwrap(),
        serde_json::from_slice::<Value>(&input).unwrap()
    );
}

#[test]
fn route_profile_selects_gemini_reasoning_dialect() {
    let translator = Translator::default();

    let mut profile = ModelCapabilities::for_model(Protocol::GenerateContent, "alias");
    profile.reasoning_levels = ReasoningLevels::GeminiFlashExtended;
    let mut decoded = translator
        .decode_http_request(request(
            "/v1/responses",
            &json!({"model":"alias","input":"hi","reasoning":{"effort":"xhigh"}}),
        ))
        .unwrap();
    decoded.extensions_mut().insert(profile);
    let gemini = payload(&translator, &decoded, Protocol::GenerateContent);
    assert_eq!(
        gemini["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "xhigh"
    );
}
