//! Decodes arbitrary inbound client requests and re-encodes them for an upstream protocol.
#![no_main]

use bytes::Bytes;
use libfuzzer_sys::fuzz_target;
use mpx_fuzz::{find, protocol, protocol_input::RESPONSES_COMPACTION, transcoder_from_flags};
use mpx_protocol::{Error, ModelRequest, Protocol, RequestExt as _};
use serde_json::{Value, value::RawValue};

const COMPACTION_PATH: &str = "/v1/responses/compact";

fn path_for(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::ChatCompletions => "/v1/chat/completions",
        Protocol::Responses => "/v1/responses",
        Protocol::Messages => "/v1/messages",
        Protocol::GenerateContent => "/v1beta/models/gemini-3-pro:generateContent",
        Protocol::Interactions => "/v1beta/interactions",
        _ => "/v1/chat/completions",
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 3 {
        return;
    }
    let client_protocol = protocol(data[0]);
    let upstream_protocol = protocol(data[1]);
    let compact = client_protocol == Protocol::Responses && data[2] & RESPONSES_COMPACTION != 0;
    let transcoder = transcoder_from_flags(data[2]);
    let body = &data[3..];
    let Ok(text) = std::str::from_utf8(body) else {
        return;
    };
    let Ok(raw) = serde_json::from_str::<Box<RawValue>>(text) else {
        return;
    };
    let path = if compact {
        COMPACTION_PATH
    } else {
        path_for(client_protocol)
    };
    let request = http::Request::post(path)
        .header("content-type", "application/json")
        .body(raw)
        .expect("static request parts are valid");
    let Ok(decoded) = transcoder.decode_request(request) else {
        return;
    };
    let json = serde_json::to_vec(decoded.body()).expect("decoded request serializes");
    let restored: ModelRequest =
        serde_json::from_slice(&json).expect("serialized model request decodes");
    assert_eq!(restored, *decoded.body());

    if compact {
        let endpoint = decoded.context().unwrap().endpoint().unwrap();
        assert!(endpoint.is_compaction());
        assert!(endpoint.is_generation());
        assert!(!endpoint.stream());
        assert!(!decoded.body().stream);
    }
    let prepared = transcoder.encode_request(&decoded, upstream_protocol);
    if compact && upstream_protocol != Protocol::Responses {
        assert!(matches!(prepared, Err(Error::InvalidRequest { .. })));
        return;
    }
    let Ok(prepared) = prepared else {
        return;
    };
    if compact {
        assert_eq!(prepared.wire.uri().path(), COMPACTION_PATH);
        assert!(prepared.reply.upstream_endpoint().is_compaction());
        assert!(!prepared.reply.upstream_endpoint().stream());
        let output: Value = serde_json::from_str(prepared.wire.body().get()).unwrap();
        assert!(output.get("stream").is_none());
    }
    let encoded = Bytes::copy_from_slice(prepared.wire.body().get().as_bytes());
    if find(body, b"__mpx").is_none() {
        assert!(
            find(&encoded, b"__mpx").is_none(),
            "internal extra key leaked into encoded request"
        );
    }
});
