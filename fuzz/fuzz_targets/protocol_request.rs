//! Decodes arbitrary client request bodies and re-encodes them for every upstream protocol.
#![no_main]

use libfuzzer_sys::fuzz_target;
use mpx_fuzz::{
    PROTOCOLS, data_ok, flags, protocol,
    protocol_input::{CaseKind, RequestInput},
    request_path, streams, translator_from_flags,
};
use mpx_protocol::prelude::*;

fuzz_target!(|input: RequestInput| {
    let client = protocol(input.client);
    let stream = streams(input.client);
    let session_flags = flags::RequestFlags::from_bits_retain(input.session);
    let translator = translator_from_flags(input.flags);
    let mut raw = http::Request::post(request_path(client, stream))
        .header("content-type", "application/json")
        .body(input.body)
        .expect("static request parts are valid");
    if session_flags.contains(flags::RequestFlags::SESSION_ID) {
        raw.headers_mut().insert(
            "x-session-id",
            http::HeaderValue::from_static("fuzz-session"),
        );
    }
    let decoded = translator.decode_request(raw);
    if input.kind != CaseKind::Raw {
        assert!(
            decoded.is_ok(),
            "generated request must decode: {decoded:?}"
        );
    }
    let Ok(mut decoded) = decoded else { return };
    // Model requests must always serialize.
    serde_json::to_vec(decoded.body()).expect("decoded request serializes");
    if session_flags.contains(flags::RequestFlags::DISABLE_REPLAY) {
        decoded.context_mut().disable_replay();
    }
    for upstream in PROTOCOLS {
        let Some(encoded) = data_ok(translator.encode_request(&decoded, upstream)) else {
            continue;
        };
        let (mut parts, body) = encoded.wire.into_parts();
        parts.extensions.clear();
        // Feed the upstream request back through the decoder as a client request.
        translator
            .decode_request(http::Request::from_parts(parts, body))
            .expect("an encoded request must decode in its target protocol");
    }
});
