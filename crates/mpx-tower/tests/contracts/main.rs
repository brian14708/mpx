// Integration tests expose no library API.
#![expect(missing_docs, reason = "integration tests expose no library API")]

#[cfg(feature = "store")]
mod capture;
mod client;
mod client_providers;
mod gateway_operations;
mod ingress;
mod passthrough;
mod upstream;

#[path = "../support/mod.rs"]
mod support;

use bytes::Bytes;
use http::{Request, Response};
use http_body_util::Full;
use mpx_codec::Transcoder;
use mpx_model::Protocol;
use mpx_tower::{BoxError, Client, ClientLayer, Ingress, IngressLayer, Upstream, transport::Body};
use serde_json::Value;
use tower::Layer;

use support::{body, collect_body, collect_json, request};

const MESSAGES_SUCCESS: &[u8] = br#"{"id":"msg-done","type":"message","role":"assistant","model":"claude-sonnet-4-8","content":[{"type":"text","text":"done"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":7,"service_tier":"standard","cache_creation_input_tokens":2,"cache_creation":{"ephemeral_5m_input_tokens":2}}}"#;

fn post_json(path: &str, value: &Value) -> Request<Full<Bytes>> {
    request(path, value).map(Full::new)
}

fn model_ingress<T>(
    transcoder: Transcoder,
    transport: T,
    protocol: Protocol,
) -> Ingress<Client<T>> {
    IngressLayer::new(transcoder.clone()).layer(
        ClientLayer::new()
            .with_transcoder(transcoder)
            .default_upstream(Upstream::new(
                protocol,
                "https://example.test".parse().unwrap(),
            ))
            .layer(transport),
    )
}

async fn unexpected_dispatch(_: Request<Body>) -> Result<Response<Full<Bytes>>, BoxError> {
    panic!("unexpected upstream dispatch");
}
