//! Decodes arbitrary complete upstream responses and re-encodes them for a client protocol.
#![no_main]

use http_body_util::Full;
use libfuzzer_sys::fuzz_target;
use mpx_fuzz::{
    block_on, clear_response_extra, client_context, collect, data_ok, find, protocol,
    protocol_input::{CaseKind, ResponseInput},
    status, translator_from_flags,
};
use mpx_protocol::{ApiError, ClientContext, ModelResponse, ModelResponseBody};
use mpx_tower::transport::HttpTranslator as _;

fuzz_target!(|input: ResponseInput| {
    let upstream_protocol = protocol(input.upstream);
    let client_protocol = protocol(input.client);
    let translator = translator_from_flags(input.flags);
    let status = status(input.upstream);
    let raw = || {
        http::Response::builder()
            .status(status)
            .header("content-type", "application/json")
            .body(Full::new(input.body.clone()))
            .expect("static response parts are valid")
    };
    let decoded = block_on(translator.decode_response(raw(), upstream_protocol));
    if input.kind != CaseKind::Raw && status.is_success() {
        assert!(
            decoded.is_ok(),
            "generated response must decode: {decoded:?}"
        );
    }
    let Ok(decoded) = decoded else { return };
    enum Expected {
        Complete(Box<ModelResponse>),
        Error(Box<ApiError>),
        Other,
    }
    let expected = match decoded.body() {
        ModelResponseBody::Complete(response) => Expected::Complete(Box::new(response.clone())),
        ModelResponseBody::Error(error) => Expected::Error(Box::new(error.clone())),
        _ => Expected::Other,
    };
    let client = ClientContext::new(upstream_protocol);
    let Some(native) = data_ok(block_on(translator.encode_response(decoded, &client))) else {
        return;
    };
    if !matches!(&expected, Expected::Other) || !status.is_success() {
        assert_eq!(native.status(), status);
    }
    let (parts, native_body) = native.into_parts();
    let Some(body) = data_ok(collect(native_body)) else {
        return;
    };
    if !matches!(&expected, Expected::Other) {
        let roundtripped = data_ok(block_on(translator.decode_response(
            http::Response::from_parts(parts, Full::new(body.clone())),
            upstream_protocol,
        )))
        .expect("native response re-decodes");
        let roundtripped = roundtripped.into_body();
        if input.kind != CaseKind::Raw {
            match (expected, roundtripped) {
                (Expected::Complete(expected), ModelResponseBody::Complete(actual)) => {
                    let mut expected = *expected;
                    clear_response_extra(&mut expected);
                    let mut actual = actual;
                    clear_response_extra(&mut actual);
                    assert_eq!(expected, actual);
                }
                (Expected::Error(expected), ModelResponseBody::Error(actual)) => {
                    assert_eq!(actual.kind, expected.kind);
                    assert_eq!(actual.retry_after, expected.retry_after);
                }
                (Expected::Other, _) => {}
                (_, actual) => panic!("native response changed body kind: {actual:?}"),
            }
        }
    }
    let decoded = block_on(translator.decode_response(raw(), upstream_protocol)).unwrap();
    if let ModelResponseBody::Complete(response) = decoded.body() {
        let json = serde_json::to_vec(response).expect("decoded response serializes");
        let restored: ModelResponse =
            serde_json::from_slice(&json).expect("serialized model response decodes");
        assert_eq!(restored, *response);
    }
    let client = client_context(input.client);
    let Some(encoded) = data_ok(block_on(translator.encode_response(decoded, &client))) else {
        return;
    };
    let (parts, body) = encoded.into_parts();
    let Some(body) = data_ok(collect(body)) else {
        return;
    };
    // Internal bookkeeping keys in extras must never reach the wire.
    if find(&input.body, b"__mpx").is_none() {
        assert!(find(&body, b"__mpx").is_none(), "internal extra key leaked");
    }
    let Some(decoded) = data_ok(block_on(translator.decode_response(
        http::Response::from_parts(parts, Full::new(body)),
        client_protocol,
    ))) else {
        return;
    };
    match decoded.into_body() {
        ModelResponseBody::Stream(events) => {
            data_ok(block_on(events.into_events()));
        }
        ModelResponseBody::Error(_) => {}
        ModelResponseBody::Complete(_) | ModelResponseBody::TokenCount(_) => {}
        _ => unreachable!("model response became passthrough"),
    }
});
