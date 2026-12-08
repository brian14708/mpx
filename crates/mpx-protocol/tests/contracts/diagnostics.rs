use mpx_protocol::{
    ClientContext, DiagnosticStage, Diagnostics, ModelResponseBody, Protocol, Translator,
    prelude::*,
};
use mpx_tower::transport::HttpTranslator as _;
use serde_json::json;

use super::{body, request};

#[test]
fn client_request_decode_diagnostics_record_the_decode_stage() {
    let decoded = Translator::default()
        .decode_http_request(request(
            "/v1/chat/completions",
            &json!({
                "model":"m",
                "messages":[{"role":"user","content":"hi"}],
                "tools":[{"type":"vendor_tool","vendor":true}]
            }),
        ))
        .unwrap();
    assert!(
        decoded
            .context()
            .unwrap()
            .diagnostics()
            .entries()
            .iter()
            .any(
                |diagnostic| diagnostic.stage == DiagnosticStage::ClientRequestDecode
                    && diagnostic.path == "tools[0]"
            )
    );
}

#[test]
fn upstream_request_encode_diagnostics_record_the_encode_stage() {
    let translator = Translator::default();
    let decoded = translator
        .decode_http_request(request(
            "/v1beta/models/gemini:generateContent",
            &json!({
                "contents":[{"role":"user","parts":[{
                    "inlineData":{"mimeType":"video/mp4","data":"AAAA"}
                }]}]
            }),
        ))
        .unwrap();
    let encoded = translator
        .encode_http_request(&decoded, Protocol::ChatCompletions)
        .unwrap();
    assert!(
        encoded
            .reply
            .diagnostics()
            .entries()
            .iter()
            .any(
                |diagnostic| diagnostic.stage == DiagnosticStage::UpstreamRequestEncode
                    && diagnostic.message.contains("video/mp4")
            )
    );
}

#[tokio::test]
async fn upstream_response_decode_diagnostics_record_the_decode_stage() {
    let response = translator_response().await;
    let diagnostics = response
        .extensions()
        .get::<Diagnostics>()
        .expect("decode diagnostics");
    assert!(diagnostics.entries().iter().any(|diagnostic| {
        diagnostic.stage == DiagnosticStage::UpstreamResponseDecode
            && diagnostic.path == "candidates"
    }));
}

#[tokio::test]
async fn client_response_encode_diagnostics_record_the_encode_stage() {
    let response = translator_response().await;
    let diagnostics = response
        .extensions()
        .get::<Diagnostics>()
        .expect("decode diagnostics")
        .clone();
    Translator::default()
        .encode_response(response, &ClientContext::new(Protocol::Messages))
        .await
        .unwrap();
    assert!(diagnostics.entries().iter().any(|diagnostic| {
        diagnostic.stage == DiagnosticStage::ClientResponseEncode
            && diagnostic.path == "response.extra"
    }));
}

async fn translator_response() -> http::Response<ModelResponseBody> {
    Translator::default()
        .decode_response(
            http::Response::new(body(
                json!({
                    "vendor":true,
                    "candidates":[
                        {"content":{"role":"model","parts":[{"text":"first"}]}},
                        {"content":{"role":"model","parts":[{"text":"second"}]}}
                    ]
                })
                .to_string(),
            )),
            Protocol::GenerateContent,
        )
        .await
        .unwrap()
}
