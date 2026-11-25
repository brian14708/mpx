//! Decodes arbitrary complete upstream responses and re-encodes them for a client protocol.
#![no_main]

use http_body_util::Full;
use libfuzzer_sys::fuzz_target;
use mpx_fuzz::{
    block_on, client_context, collect, data_ok, find, flags, protocol,
    protocol_input::{CaseKind, ResponseInput},
    status, translator_from_flags,
};
use mpx_protocol::{ClientContext, ModelResponseBody, prelude::*};

fuzz_target!(|input: ResponseInput| {
    let upstream_protocol = protocol(input.upstream);
    let client_protocol = protocol(input.client);
    let client_flags = flags::SelectorFlags::from_bits_retain(input.client);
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
    // Unedited native responses, including non-JSON HTTP errors, replay exactly.
    let Some(native) = data_ok(block_on(
        translator.encode_response(decoded, &ClientContext::new(upstream_protocol)),
    )) else {
        return;
    };
    assert_eq!(native.status(), status);
    let Some(body) = data_ok(collect(native.into_body())) else {
        return;
    };
    assert_eq!(body, input.body);
    let mut decoded = block_on(translator.decode_response(raw(), upstream_protocol)).unwrap();
    if let ModelResponseBody::Complete(response) = decoded.body() {
        serde_json::to_vec(response).expect("decoded response serializes");
    }
    if client_flags.contains(flags::SelectorFlags::DISABLE_RESPONSE_REPLAY) {
        decoded.disable_replay();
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
    if let ModelResponseBody::Stream(events) = decoded.into_body() {
        data_ok(block_on(events.into_events()));
    }
});
