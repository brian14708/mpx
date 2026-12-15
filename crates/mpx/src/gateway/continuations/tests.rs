use std::convert::Infallible;

use bytes::Bytes;
use futures_util::StreamExt as _;
use http::{HeaderValue, StatusCode, header};
use http_body_util::{BodyExt as _, Full};
use hyper::{body::Incoming, server::conn::http1};
use hyper_util::{
    client::legacy::Client,
    rt::{TokioExecutor, TokioIo},
};
use mpx_catalog::{Catalog, Pricing};
use mpx_codec::EventStream;
use mpx_model::{ApiError, ApiErrorKind, Extensions};
use mpx_store::{Recorder, RecorderConfig, Sqlite};
use serde_json::{Value, json};
use tokio::{
    net::TcpListener,
    sync::{oneshot, watch},
};

use super::*;
use crate::{
    gateway::{build, serve},
    provider::Target,
};

fn registry() -> Arc<Registry> {
    let protocol = Protocol::Interactions;
    Registry::new(
        protocol,
        &Upstream::new(protocol, "https://example.test".parse().unwrap()),
    )
    .unwrap()
}

fn request(session: &str, previous: Option<&str>) -> Request<ModelRequest> {
    let body = ModelRequest::builder()
        .model("m")
        .protocol(Protocol::Interactions)
        .session_id(session)
        .maybe_previous_response_id(previous)
        .build();
    Request::new(body)
}

fn authorized(registry: &Arc<Registry>, session: &str, id: &str) -> bool {
    let mut followup = request(session, Some(id));
    registry.prepare(&mut followup).unwrap();
    followup.extensions().get::<ContinuationOrigin>().is_some()
}

#[tokio::test]
async fn streams_grant_only_the_final_id_on_success() {
    let registry = registry();
    let issue = |events| {
        let mut response = Response::new(ResponseBody::Model(ModelResponseBody::Stream(
            EventStream::from_events(events),
        )));
        registry
            .prepare(&mut request("a", None))
            .unwrap()
            .observe(&mut response);
        let ResponseBody::Model(ModelResponseBody::Stream(stream)) = response.into_body() else {
            unreachable!()
        };
        stream
    };
    let start = StreamEvent::MessageStart {
        protocol: Some(Protocol::Interactions),
        id: "early".into(),
        model: "m".into(),
        extensions: Extensions::default(),
    };
    let stop = StreamEvent::MessageStop {
        stop_reason: StopReason::EndTurn.into(),
    };
    let mut abandoned = issue(vec![start.clone(), stop.clone()]);
    assert_eq!(abandoned.next().await.unwrap().unwrap(), start);
    drop(abandoned);
    assert!(!authorized(&registry, "a", "early"));
    let failed = StreamEvent::Error {
        error: Box::new(ApiError::new(ApiErrorKind::Internal, "stream failed")),
    };
    for events in [
        vec![start.clone()],
        vec![start.clone(), failed, stop.clone()],
        vec![
            start.clone(),
            StreamEvent::ResponseId {
                id: "x".repeat(MAX_KEY_BYTES + 1).into(),
            },
            stop.clone(),
        ],
        vec![
            start.clone(),
            StreamEvent::MessageStop {
                stop_reason: StopReason::Incomplete.into(),
            },
        ],
    ] {
        assert_eq!(issue(events.clone()).into_events().await.unwrap(), events);
        assert!(!authorized(&registry, "a", "early"));
    }
    let events = vec![start, StreamEvent::ResponseId { id: "final".into() }, stop];
    let response = issue(events.clone());
    assert!(!authorized(&registry, "a", "final"));
    assert_eq!(response.into_events().await.unwrap(), events);
    assert!(!authorized(&registry, "a", "early"));
    assert!(authorized(&registry, "a", "final"));
    assert!(!authorized(&registry, "b", "final"));
}

#[test]
fn grants_are_bounded_and_private_to_each_gateway() {
    let first = registry();
    let second = registry();
    assert_ne!(first.scope(), second.scope());
    assert!(
        first
            .prepare(&mut request(&"x".repeat(MAX_KEY_BYTES + 1), None))
            .is_none()
    );
    let pending = first.prepare(&mut request("session", None)).unwrap();
    for i in 0..=MAX_ORIGINS {
        pending.issue(&i.to_string().into(), &StopReason::EndTurn.into());
    }
    assert!(!authorized(&first, "session", "0"));
    assert!(authorized(&first, "session", "1"));
    assert!(!authorized(&second, "session", "1"));
    assert!(Registry::new(Protocol::Responses, &first.upstream).is_none());
}

async fn mock_reply(
    req: Request<Incoming>,
    field: &str,
) -> Result<Response<Full<Bytes>>, Infallible> {
    let bytes = req.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["model"], "selected");
    let id = if body[field].is_null() {
        "parent"
    } else {
        assert_eq!(body[field], "parent");
        "child"
    };
    let mut reply = json!({"id":id, "model":"selected", "status":"completed"});
    if field == "previous_response_id" {
        reply["output"] = json!([{"type":"message", "role":"assistant", "content":[{"type":"output_text","text":"ok"}]}]);
    } else {
        reply["steps"] = json!([{"type":"model_output","content":[{"type":"text","text":"ok"}]}]);
    }
    Ok(Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(reply.to_string())))
        .unwrap())
}

#[tokio::test]
async fn translated_gateway_forwards_only_known_same_session_followups() {
    for (protocol, path, field) in [
        (Protocol::Responses, "/v1/responses", "previous_response_id"),
        (
            Protocol::Interactions,
            "/v1/interactions",
            "previous_interaction_id",
        ),
    ] {
        let upstream = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let base = format!("http://{}", upstream.local_addr().unwrap())
            .parse()
            .unwrap();
        let upstream_task = tokio::spawn(async move {
            let (socket, _) = upstream.accept().await.unwrap();
            let service = hyper::service::service_fn(move |req| mock_reply(req, field));
            http1::Builder::new()
                .serve_connection(TokioIo::new(socket), service)
                .await
                .unwrap();
        });
        let recorder =
            Recorder::new(Sqlite::memory().await.unwrap(), RecorderConfig::default()).unwrap();
        let gateway = build(
            Target {
                upstream: Upstream::new(protocol, base),
                provider: if protocol == Protocol::Responses {
                    "openai"
                } else {
                    "gemini"
                },
                model: Some("selected".into()),
                key_env: "MOCK_KEY".into(),
                credential: (
                    header::AUTHORIZATION,
                    HeaderValue::from_static("Bearer upstream"),
                ),
            },
            protocol,
            "local",
            "test".into(),
            recorder.clone(),
            watch::channel(Catalog::default()).1,
            watch::channel(Pricing::default()).1,
            None,
        )
        .unwrap();
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, shutdown) = oneshot::channel();
        let gateway_task = tokio::spawn(serve(listener, gateway, shutdown));
        let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
        for (session, previous, expected) in [
            ("a", Some("unknown"), None),
            ("a", None, Some("parent")),
            ("b", Some("parent"), None),
            ("a", Some("parent"), Some("child")),
        ] {
            let mut body = json!({"model":"client", "input":"hi"});
            if protocol == Protocol::Responses {
                body["metadata"] = json!({"session_id":session});
            } else {
                body["webhook_config"] = json!({"user_metadata":{"session_id":session}});
            }
            if let Some(previous) = previous {
                body[field] = json!(previous);
            }
            let request = Request::post(format!("http://{address}/test{path}"))
                .header(header::AUTHORIZATION, "Bearer local")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from(body.to_string())))
                .unwrap();
            let response = client.request(request).await.unwrap();
            let status = response.status();
            let body = response.into_body().collect().await.unwrap().to_bytes();
            let reply: Value = serde_json::from_slice(&body).unwrap();
            if let Some(id) = expected {
                assert_eq!(status, StatusCode::OK, "{reply}");
                assert_eq!(reply["id"], id);
            } else {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
                assert!(reply.to_string().contains("authorized origin"), "{reply}");
            }
        }
        drop(client);
        stop.send(()).unwrap();
        gateway_task.await.unwrap().unwrap();
        upstream_task.await.unwrap();
        assert_eq!(recorder.shutdown().await.committed, 4);
    }
}
