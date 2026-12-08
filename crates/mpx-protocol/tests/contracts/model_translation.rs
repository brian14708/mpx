use mpx_protocol::RequestExt as _;
use mpx_tower::transport::HttpTranslator as _;

use ::http::Response as HttpResponse;
use mpx_protocol::{
    AssistantPrefill, ClientContext, DiagnosticSeverity, Endpoint, Error, Protocol,
    RouteCapabilities, Support, Translator,
};
use serde_json::{Value, json};

use super::{body, request, sse_frames, sse_json, transcode_sse};

#[tokio::test]
async fn fragmented_messages_signature_is_reassembled() {
    let wire = transcode_sse(
        &Translator::default(),
        Protocol::Messages,
        Protocol::Messages,
        sse_frames(&[
            json!({"type":"message_start","message":{"id":"msg_1","model":"m","content":[]}}),
            json!({"type":"content_block_start","index":0,
                "content_block":{"type":"thinking","thinking":"plan","signature":""}}),
            json!({"type":"content_block_delta","index":0,
                "delta":{"type":"signature_delta","signature":"c2"}}),
            json!({"type":"content_block_delta","index":0,
                "delta":{"type":"signature_delta","signature":"ln"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_stop"}),
        ]),
        false,
    )
    .await;
    let response: Value = serde_json::from_slice(&wire).unwrap();
    assert_eq!(
        response["content"][0],
        json!({"type":"thinking","thinking":"plan","signature":"c2ln"})
    );
}

#[tokio::test]
async fn responses_reasoning_seal_round_trips_through_messages() {
    let translator = Translator::default();
    let reasoning = json!({
        "id":"rs_original", "type":"reasoning",
        "summary":[{"type":"summary_text","text":"I checked the input."}],
        "encrypted_content":"opaque-openai-state"
    });
    let answer = json!({"id":"msg_original","type":"message","role":"assistant",
        "content":[{"type":"output_text","text":"answer","annotations":[]}]});
    let completed = json!({"id":"r","model":"m","status":"completed","output":[reasoning,answer]});
    let frames = sse_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m","output":[]}}),
        json!({"type":"response.output_item.added","output_index":0,
            "item":{"id":"rs_original","type":"reasoning","summary":[]}}),
        json!({"type":"response.reasoning_summary_text.delta","output_index":0,
            "delta":"I checked the input."}),
        json!({"type":"response.output_item.done","output_index":0,"item":reasoning}),
        json!({"type":"response.completed","response":completed}),
    ]);

    for upstream_stream in [false, true] {
        for client_stream in [false, true] {
            let wire = if upstream_stream {
                transcode_sse(
                    &translator,
                    Protocol::Responses,
                    Protocol::Messages,
                    frames.clone(),
                    client_stream,
                )
                .await
            } else {
                let upstream = HttpResponse::new(body(completed.to_string()));
                let response = translator
                    .decode_response(upstream, Protocol::Responses)
                    .await
                    .unwrap();
                let client = ClientContext::new(
                    Endpoint::from(Protocol::Messages).with_stream(client_stream),
                );
                let wire = translator.encode_response(response, &client).await.unwrap();
                super::collect_body(wire.into_body()).await
            };
            let thinking = if client_stream {
                let frames = sse_json(&wire).await;
                let start = frames
                    .iter()
                    .find(|frame| frame["type"] == "content_block_start")
                    .unwrap();
                let mut block = start["content_block"].clone();
                assert_eq!(start["index"], 0);
                assert_eq!(block["signature"], "");
                let pair = frames
                    .windows(2)
                    .find(|pair| pair[0]["delta"]["type"] == "signature_delta")
                    .expect("signature delta before the thinking block stops");
                assert_eq!(pair[0]["index"], start["index"]);
                assert_eq!(pair[1]["type"], "content_block_stop");
                assert_eq!(pair[1]["index"], start["index"]);
                block["signature"] = pair[0]["delta"]["signature"].clone();
                let mut displayed = block["thinking"].as_str().unwrap().to_owned();
                for frame in &frames {
                    if frame["index"] == start["index"]
                        && frame["delta"]["type"] == "thinking_delta"
                    {
                        displayed.push_str(frame["delta"]["thinking"].as_str().unwrap());
                    }
                }
                block["thinking"] = json!(displayed);
                block
            } else {
                serde_json::from_slice::<Value>(&wire).unwrap()["content"][0].clone()
            };
            assert_eq!(thinking["type"], "thinking");
            assert_ne!(thinking["signature"].as_str().unwrap(), "");

            let next = translator
                .decode_http_request(request(
                    "/v1/messages",
                    &json!({"model":"m","max_tokens":64,"messages":[
                        {"role":"user","content":"hi"},
                        {"role":"assistant","content":[thinking,{"type":"text","text":"answer"}]},
                        {"role":"user","content":"continue"}
                    ]}),
                ))
                .unwrap();
            let to_responses = translator
                .encode_http_request(&next, Protocol::Responses)
                .unwrap();
            let wire: Value = serde_json::from_slice(to_responses.wire.body()).unwrap();
            assert_eq!(wire["input"][1], reasoning);

            let to_anthropic = translator
                .encode_http_request(&next, Protocol::Messages)
                .unwrap();
            let wire: Value = serde_json::from_slice(to_anthropic.wire.body()).unwrap();
            assert_eq!(
                wire["messages"][1]["content"],
                json!([{"type":"text","text":"answer"}])
            );
        }
    }
}

#[tokio::test]
async fn gemini_thinking_signature_round_trips_through_messages() {
    let translator = Translator::default();
    let thought = json!({"text":"check the input","thought":true,"thoughtSignature":"c2ln"});
    let upstream = HttpResponse::new(body(
        json!({"candidates":[{"content":{"role":"model","parts":[thought,{"text":"answer"}]},
            "finishReason":"STOP"}]})
        .to_string(),
    ));
    let response = translator
        .decode_response(upstream, Protocol::GenerateContent)
        .await
        .unwrap();
    let client = ClientContext::new(Protocol::Messages);
    let response = translator.encode_response(response, &client).await.unwrap();
    let response = super::collect_body(response.into_body()).await;
    let response: Value = serde_json::from_slice(&response).unwrap();

    let next = translator
        .decode_http_request(request(
            "/v1/messages",
            &json!({"model":"m","max_tokens":64,"messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","content":response["content"]},
                {"role":"user","content":"continue"}
            ]}),
        ))
        .unwrap();
    let replay = translator
        .encode_http_request(&next, Protocol::GenerateContent)
        .unwrap();
    let replay: Value = serde_json::from_slice(replay.wire.body()).unwrap();
    assert_eq!(replay["contents"][1]["parts"][0], thought);
}

#[tokio::test]
async fn free_form_tool_input_keeps_its_type_and_spelling_across_reply_modes() {
    let translator = Translator::default();
    let input = "{}\nline two";
    let frames = sse_frames(&[
        json!({"id":"c","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"custom-1","type":"custom","custom":{"name":"editor","input":"{}"}}]}}]}),
        json!({"id":"c","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"custom":{"input":"\nline two"}}]},"finish_reason":"tool_calls"}]}),
    ]) + "data: [DONE]\n\n";
    for stream in [false, true] {
        let result = transcode_sse(
            &translator,
            Protocol::ChatCompletions,
            Protocol::Responses,
            frames.clone(),
            stream,
        )
        .await;
        let response = if stream {
            sse_json(&result).await.pop().unwrap()["response"].clone()
        } else {
            serde_json::from_slice::<Value>(&result).unwrap()
        };
        let call = &response["output"][0];
        assert_eq!(call["type"], "custom_tool_call");
        assert_eq!(call["call_id"], "custom-1");
        assert_eq!(call["input"], input);
        let next = translator.decode_http_request(request("/v1/responses", &json!({"model":"m","input":[call,{"type":"custom_tool_call_output","call_id":"custom-1","output":"ok"}]}))).unwrap();
        assert!(
            matches!(&next.body().messages[0].content[0], mpx_protocol::ContentBlock::ToolCall { arguments, .. } if arguments.is_text() && arguments.as_str() == input)
        );
    }
}

#[test]
fn discovery_stays_with_the_result_that_introduced_the_tools() {
    let translator = Translator::default();
    let found = json!([
        {"type":"function","name":"one","parameters":{},"strict":false},
        {"type":"namespace","name":"clock","tools":[
            {"type":"function","name":"two","parameters":{},"strict":true}
        ]}
    ]);
    let decoded = translator.decode_http_request(request("/v1/responses", &json!({
        "model":"m", "input":[
            {"type":"tool_search_call","call_id":"search","execution":"client","arguments":{}},
            {"type":"tool_search_output","call_id":"search","execution":"client","tools":found},
            {"role":"user","content":"use it"}
        ]
    }))).unwrap();
    assert!(matches!(&decoded.body().messages[1].content[0],
            mpx_protocol::ContentBlock::ToolResult { discovered_tools: Some(tools), .. }
            if matches!(&tools[..], [_, mpx_protocol::Tool::Function { name, .. }] if name == "two" && tools[1].namespace() == Some("clock"))));
    let wire = translator
        .encode_http_request(&decoded, Protocol::Responses)
        .unwrap()
        .wire;
    let wire: Value = serde_json::from_slice(wire.body()).unwrap();
    assert_eq!(wire["input"][1]["tools"], found);
    assert_eq!(wire["input"][2]["role"], "user");
}

#[test]
fn chat_custom_tool_results_follow_the_type_of_the_preceding_call() {
    let translator = Translator::default();
    let decoded = translator.decode_http_request(request("/v1/chat/completions", &json!({
        "model":"m","messages":[
            {"role":"user","content":"hello"},
            {"role":"assistant","tool_calls":[
                {"id":"editor-1","type":"custom","custom":{"name":"editor","input":"{}\nsecond line"}},
                {"id":"lookup-1","type":"function","function":{"name":"lookup","arguments":"{ \"x\": 1 }"}}
            ]},
            {"role":"tool","tool_call_id":"lookup-1","content":"found"},
            {"role":"tool","tool_call_id":"editor-1","content":"done"}
        ]
    }))).unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Responses)
        .unwrap();
    let wire: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert_eq!(wire["input"][1]["input"], "{}\nsecond line");
    assert_eq!(wire["input"][2]["arguments"], "{ \"x\": 1 }");
    assert_eq!(wire["input"][3]["type"], "function_call_output");
    assert_eq!(wire["input"][4]["type"], "custom_tool_call_output");
    assert_eq!(wire["input"][4]["call_id"], "editor-1");
}

#[test]
fn chat_rejects_legacy_prefill_flags() {
    let translator = Translator::default();
    for field in ["prefix", "partial"] {
        for value in [json!(true), json!(false), Value::Null] {
            let input = json!({"model":"m","messages":[
                {"role":"user","content":"hello"},
                {"role":"assistant","content":"I am",(field):value}
            ]});
            assert!(
                matches!(translator.decode_http_request(request("/v1/chat/completions", &input)),
                Err(Error::InvalidRequest { message, .. }) if message.contains(field))
            );
        }
    }
    let ordinary = json!({"model":"m","messages":[
        {"role":"user","content":"hello"}, {"role":"assistant","content":"I am"}
    ]});
    let decoded = translator
        .decode_http_request(request("/v1/chat/completions", &ordinary))
        .unwrap();
    assert_eq!(decoded.body().assistant_prefill, None);
}

#[test]
fn messages_answer_prefill_is_native_and_validated_for_the_selected_route() {
    let translator = Translator::default();
    let input = json!({"model":"m","max_tokens":100,"messages":[
        {"role":"user","content":"hello"}, {"role":"assistant","content":"I am"}
    ]});
    let mut decoded = translator
        .decode_http_request(request("/v1/messages", &input))
        .unwrap();
    assert_eq!(
        decoded.body().assistant_prefill,
        Some(AssistantPrefill::Answer)
    );
    decoded.context_mut().set_route_capabilities(Some(
        RouteCapabilities::builder()
            .assistant_prefill(Support::Native)
            .build(),
    ));
    let wire = translator
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap()
        .wire;
    let wire: Value = serde_json::from_slice(wire.body()).unwrap();
    assert_eq!(
        wire["messages"],
        json!([
            {"role":"user","content":[{"type":"text","text":"hello"}]},
            {"role":"assistant","content":[{"type":"text","text":"I am"}]}
        ])
    );

    for protocol in [Protocol::ChatCompletions, Protocol::Responses] {
        assert!(matches!(
            translator.encode_http_request(&decoded, protocol),
            Err(Error::InvalidRequest { .. })
        ));
    }
    decoded
        .context_mut()
        .set_route_capabilities(Some(RouteCapabilities::default()));
    assert!(
        translator
            .encode_http_request(&decoded, Protocol::Messages)
            .is_err()
    );

    decoded.context_mut().set_route_capabilities(Some(
        RouteCapabilities::builder()
            .assistant_prefill(Support::Native)
            .build(),
    ));
    decoded.body_mut().messages.swap(0, 1);
    assert!(
        translator
            .encode_http_request(&decoded, Protocol::Messages)
            .is_err()
    );
}

#[tokio::test]
async fn token_scores_survive_live_buffered_and_synthesized_replies() {
    let translator = Translator::default();
    let decoded = translator.decode_http_request(request("/v1/chat/completions", &json!({
        "model":"m", "messages":[{"role":"user","content":"hello"}],"logprobs":true,"top_logprobs":1
    }))).unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Responses)
        .unwrap();
    let encoded: Value = serde_json::from_slice(encoded.wire.body()).unwrap();
    assert_eq!(
        encoded["include"],
        json!([
            "message.output_text.logprobs",
            "reasoning.encrypted_content"
        ])
    );
    assert_eq!(encoded["top_logprobs"], 1);

    let score = json!({"token":"é","bytes":[195,169],"logprob":-0.1,"top_logprobs":[{"token":"è","bytes":[195,168],"logprob":-2.2}]});
    let input = sse_frames(&[
        json!({"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"é"},"logprobs":{"content":[score]}}]}),
        json!({"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
    ]) + "data: [DONE]\n\n";
    for stream in [false, true] {
        let result = transcode_sse(
            &translator,
            Protocol::ChatCompletions,
            Protocol::Responses,
            input.clone(),
            stream,
        )
        .await;
        if stream {
            let events = sse_json(&result).await;
            let delta = events
                .iter()
                .find(|event| event["type"] == "response.output_text.delta")
                .unwrap();
            assert_eq!(delta["logprobs"], json!([score]));
            let completed = events.last().unwrap();
            assert_eq!(
                completed["response"]["output"][0]["content"][0]["logprobs"],
                json!([score])
            );
        } else {
            let result: Value = serde_json::from_slice(&result).unwrap();
            assert_eq!(
                result["output"][0]["content"][0]["logprobs"],
                json!([score])
            );
        }
    }

    let complete = HttpResponse::new(body(json!({"id":"r","model":"m","status":"completed","output":[{"id":"m1","type":"message","role":"assistant","content":[{"type":"output_text","text":"é","logprobs":[score]}]}]}).to_string()));
    let complete = translator
        .decode_response(complete, Protocol::Responses)
        .await
        .unwrap();
    let client = ClientContext::new(Endpoint::from(Protocol::ChatCompletions).with_stream(true));
    let wire = translator.encode_response(complete, &client).await.unwrap();
    let events = sse_json(&super::collect_body(wire.into_body()).await).await;
    let scored = events
        .iter()
        .find(|event| event["choices"][0]["delta"]["content"] == "é")
        .unwrap();
    assert_eq!(scored["choices"][0]["logprobs"]["content"], json!([score]));
}

#[tokio::test]
async fn responses_terminal_snapshot_adds_scores_after_the_part_closes() {
    let translator = Translator::default();
    let first = json!({"token":"a","bytes":[97],"logprob":-0.1,"top_logprobs":[]});
    let second = json!({"token":"b","bytes":[98],"logprob":-0.2,"top_logprobs":[]});
    let part = json!({"type":"output_text","text":"ab","logprobs":[]});
    let item = json!({"type":"message","id":"msg","role":"assistant","content":[part]});
    let mut scored = item.clone();
    scored["content"][0]["logprobs"] = json!([first, second]);
    let frames = sse_frames(&[
        json!({"type":"response.created","response":{"id":"r","model":"m"}}),
        json!({"type":"response.output_item.added","output_index":0,"item":{"id":"msg","type":"message","role":"assistant","content":[]}}),
        json!({"type":"response.content_part.added","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}}),
        json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"a","logprobs":[first]}),
        json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"b"}),
        json!({"type":"response.content_part.done","output_index":0,"content_index":0,"part":part}),
        json!({"type":"response.output_item.done","output_index":0,"item":item}),
        json!({"type":"response.completed","response":{"id":"r","model":"m","output":[scored]}}),
    ]);
    let buffered = transcode_sse(
        &translator,
        Protocol::Responses,
        Protocol::ChatCompletions,
        frames.clone(),
        false,
    )
    .await;
    let buffered: Value = serde_json::from_slice(&buffered).unwrap();
    assert_eq!(buffered["choices"][0]["message"]["content"], "ab");
    assert_eq!(
        buffered["choices"][0]["logprobs"]["content"],
        json!([first, second])
    );

    let streamed = transcode_sse(
        &translator,
        Protocol::Responses,
        Protocol::Responses,
        frames,
        true,
    )
    .await;
    let streamed = sse_json(&streamed).await;
    let completed = &streamed.last().unwrap()["response"]["output"][0]["content"][0];
    assert_eq!(completed["text"], "ab");
    assert_eq!(completed["logprobs"], json!([first, second]));
}

#[test]
fn url_safe_inline_base64_is_normalized() {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({"model":"m","messages":[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,ab-_cd"}}
            ]}]}),
        ))
        .unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::Messages)
        .unwrap();
    let body: Value = serde_json::from_slice(&encoded.wire.into_body()).unwrap();
    let source = &body["messages"][0]["content"][0]["source"];
    assert_eq!(source["data"], "ab+/cd==", "{body}");
    assert!(encoded.reply.diagnostics().entries().iter().any(|entry| {
        entry.path == "messages.content.source" && entry.severity == DiagnosticSeverity::Info
    }));
}
