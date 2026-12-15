//! Decodes arbitrary inbound client requests and re-encodes them for an upstream protocol.
#![no_main]

use libfuzzer_sys::fuzz_target;
use mpx_codec::{Diagnostics, Error, RequestExt as _};
use mpx_fuzz::{
    assert_model_roundtrip, assert_no_internal_keys, data_ok, protocol,
    protocol_input::{RESPONSES_COMPACTION, request_profile},
    transcoder_from_flags,
};
use mpx_model::{
    DiagnosticKind, EnumToken, ModelRequest, Protocol, ReasoningEffort,
    capability::{ModelCapabilities, ModelMatch},
};
use serde_json::{Value, value::RawValue};

const COMPACTION_PATH: &str = "/v1/responses/compact";

fn path_for(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::ChatCompletions => "/v1/chat/completions",
        Protocol::Responses => "/v1/responses",
        Protocol::Messages => "/v1/messages",
        Protocol::GenerateContent => "/v1beta/models/gemini-3-pro:generateContent",
        Protocol::Interactions => "/v1beta/interactions",
    }
}

fn check_control<T: Eq + std::fmt::Debug>(
    path: &str,
    input: Option<&EnumToken<T>>,
    output: Option<&EnumToken<T>>,
    native: bool,
    target: Protocol,
    diagnostics: &Diagnostics,
) {
    let Some(input) = input else { return };
    if native
        || (input.value().is_some()
            && matches!(target, Protocol::ChatCompletions | Protocol::Responses))
    {
        assert_eq!(Some(input), output, "{path} changed");
        return;
    }
    assert!(output.is_none(), "{path} escaped its native route");
    assert!(
        diagnostics
            .entries()
            .iter()
            .any(|d| d.path == path && d.kind == DiagnosticKind::Dropped),
        "{path} disappeared without a diagnostic"
    );
}

fn check_route(
    input: &ModelRequest,
    output: &ModelRequest,
    profile: ModelCapabilities,
    diagnostics: &Diagnostics,
) {
    let target = profile.protocol();
    assert_eq!(output.protocol, Some(target));
    let equivalent = profile.model_match == ModelMatch::Equivalent;
    let native = equivalent && input.protocol == Some(target);
    let effort = output.reasoning_effort();
    if profile.reasoning_efforts.is_advertised() {
        if let Some(label) = output.reasoning_effort_label() {
            // Messages expresses "off" via the thinking mode, outside its effort list.
            assert!(
                effort.is_some_and(|level| profile.reasoning_efforts.contains(level))
                    || profile.reasoning_efforts.wire_label(label).is_some()
                    || (target == Protocol::Messages && effort == Some(ReasoningEffort::Off))
            );
        }
    } else if native {
        assert_eq!(
            input.reasoning_effort_label(),
            output.reasoning_effort_label()
        );
    }
    if !equivalent {
        assert!(output.sampling.temperature.is_none());
        assert!(output.sampling.top_p.is_none());
        assert!(output.sampling.top_k.is_none());
    } else if native {
        assert_eq!(input.sampling.temperature, output.sampling.temperature);
        assert_eq!(input.sampling.top_p, output.sampling.top_p);
        assert_eq!(input.sampling.top_k, output.sampling.top_k);
    } else if target == Protocol::Messages
        && effort.is_none()
        && input.reasoning_summary().is_none()
    {
        // Dropping an unfamiliar control cannot enable thinking and suppress sampling.
        assert_eq!(input.sampling.temperature, output.sampling.temperature);
    }
    // Without a route manifest the destination must carry the guarantee itself.
    if let Some(format) = &input.output_format
        && format.strict == Some(true)
    {
        let projected = output
            .output_format
            .as_ref()
            .expect("strict output was lost");
        assert_eq!(projected.strict, Some(true));
        assert_eq!(projected.schema, format.schema);
    }
    check_control(
        "service_tier",
        input.service_tier.as_ref(),
        output.service_tier.as_ref(),
        native,
        target,
        diagnostics,
    );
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
    let Some(mut decoded) = data_ok(transcoder.decode_request(request)) else {
        return;
    };
    assert_model_roundtrip(decoded.body());

    if compact {
        let endpoint = decoded.context().unwrap().endpoint().unwrap();
        assert!(endpoint.is_compaction());
        assert!(endpoint.is_generation());
        assert!(!endpoint.stream());
        assert!(!decoded.body().stream);
    }
    let profile = request_profile(upstream_protocol, data[2]);
    decoded
        .context_mut()
        .set_model_capabilities(profile.clone());
    let prepared = transcoder.encode_request(&decoded, upstream_protocol);
    if compact && upstream_protocol != Protocol::Responses {
        assert!(matches!(prepared, Err(Error::InvalidRequest { .. })));
        return;
    }
    let Some(prepared) = data_ok(prepared) else {
        return;
    };
    if compact {
        assert_eq!(prepared.wire.uri().path(), COMPACTION_PATH);
        assert!(prepared.reply.upstream_endpoint().is_compaction());
        assert!(!prepared.reply.upstream_endpoint().stream());
        let output: Value = serde_json::from_str(prepared.wire.body().get()).unwrap();
        assert!(output.get("stream").is_none());
    }
    assert_no_internal_keys(body, prepared.wire.body().get().as_bytes());
    if !compact
        && let Some(profile) = profile
        && let Some(projected) = data_ok(transcoder.decode_request(prepared.wire))
    {
        check_route(
            decoded.body(),
            projected.body(),
            profile,
            prepared.reply.diagnostics(),
        );
    }
});
