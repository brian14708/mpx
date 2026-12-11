use std::collections::BTreeMap;

use http::{Request, StatusCode};
use mpx_graph::{CallOutcome, CallRecord};
use mpx_protocol::{Message, ModelRequest, ModelResponse, Protocol, Usage};
use mpx_store::{
    AttemptLog, Bundle, ConversationKey, Event, HttpMetadata, Outcome, RawBody, RawExchange,
    RequestLog, Sqlite,
};
use serde_json::json;
use topcoat::router::{Body, LayerFn, Router, to_bytes};

use crate::OWNER;

use super::{Viewer, browse, detail, payload, transcript, viewer_headers};

pub(super) fn captured_prompt(
    id: &str,
    started_at: u64,
    messages: &str,
    input_tokens: u64,
    cache_reads: Option<u64>,
) -> Bundle {
    let protocol = Protocol::Responses;
    let event = Event {
        started_at,
        observed_at: started_at + 1,
        duration_ns: 1,
        time_to_first_token_ns: None,
        time_per_output_token_ns: None,
        protocol: Some(protocol.as_str().into()),
        operation: Some("generate".into()),
        provider: None,
        model: Some("test".into()),
        response_model: None,
        service_tier: None,
        http: HttpMetadata {
            url: Some("https://upstream.example/v1/responses".into()),
            ..HttpMetadata::default()
        },
        outcome: Outcome::Complete,
        error: None,
        streaming: false,
        stream_end: None,
        usage: Usage::builder()
            .input_tokens(input_tokens)
            .maybe_cached_input_tokens(cache_reads)
            .build(),
        cost: None,
        trace: None,
        attributes: BTreeMap::new(),
        extensions: mpx_protocol::Extensions::new(),
        source: None,
    };
    let messages: Vec<_> = messages
        .chars()
        .map(|text| json!({"role": "user", "content": text.to_string()}))
        .collect();
    let raw = RawExchange {
        request: Some(RawBody {
            complete: true,
            bytes: serde_json::to_vec(&json!({"model": "test", "input": messages})).unwrap(),
        }),
        response: None,
    };
    Bundle {
        request: RequestLog {
            call_kind: None,
            owner: OWNER.into(),
            request_id: id.into(),
            conversation: ConversationKey::from_session(OWNER, "session"),
            event: event.clone(),
            diagnostics: Vec::new(),
            transcript_omission: None,
            raw: Some(raw.clone()),
            raw_omission: None,
        },
        attempts: vec![AttemptLog {
            ordinal: 0,
            estimate: None,
            event,
            sent_tier: None,
            cache_write_hint: mpx_protocol::CacheWriteHint::default(),
            usage_incomplete: false,
            raw: Some(raw),
            raw_omission: None,
        }],
        call: None,
    }
}

pub(super) fn call_bundle(id: &str, sequence: u64, messages: Vec<Message>) -> Bundle {
    let mut bundle = captured_prompt(id, sequence, "prompt", 10, None);
    bundle.call = Some(
        CallRecord::builder()
            .id(id)
            .sequence(sequence)
            .request(
                ModelRequest::builder()
                    .model("test")
                    .messages(messages)
                    .build(),
            )
            .outcome(CallOutcome::complete(
                ModelResponse::builder().id(id).model("test").build(),
            ))
            .build(),
    );
    bundle
}

pub(super) async fn viewer_router(store: &Sqlite) -> Router {
    Router::builder()
        .with(Viewer::new(store.clone()).await)
        .layer(LayerFn::new(None::<&str>, viewer_headers))
        .page(browse::requests_page)
        .page(browse::session_page)
        .page(detail::request_page)
        .page(transcript::conversation_page)
        .page(transcript::transcript)
        .route(transcript::download_atif)
        .route(payload::body_preview)
        .route(payload::download_exchange)
        .build()
}

pub(super) fn get(path: &str) -> Request<Body> {
    Request::get(path).body(Body::empty()).unwrap()
}

pub(super) async fn page(router: &Router, path: &str) -> String {
    let response = router.handle(get(path)).await;
    assert_eq!(response.status(), StatusCode::OK, "GET {path}");
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}
