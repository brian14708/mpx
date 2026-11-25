use std::{
    convert::Infallible,
    sync::{Arc, Mutex},
};

use bytes::Bytes;
use futures_util::TryStreamExt;
use http::{Method, Request, Response, StatusCode, header};
use http_body_util::{BodyExt, Full};
use mpx_protocol::{Body, Protocol, ResponseScope, ResponsesSocket, ResponsesStore, Translator};
use mpx_tower::{ClientLayer, IngressLayer, Upstream};
use serde_json::{Value, json};
use tower::{Layer, ServiceExt, service_fn};

use super::{collect_json, post_json, sse_frames, sse_json};

fn scoped(caller: &str, mut request: Request<Full<Bytes>>) -> Request<Full<Bytes>> {
    request
        .extensions_mut()
        .insert(ResponseScope::new(caller, "conversation"));
    request
}

fn resource_request(method: Method, uri: &str, caller: &str) -> Request<Full<Bytes>> {
    scoped(
        caller,
        Request::builder()
            .method(method)
            .uri(uri)
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
}

#[tokio::test]
async fn responses_replay_and_resource_operations_require_matching_scope() {
    let translator = Translator::default();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let transport = service_fn({
        let requests = Arc::clone(&requests);
        move |request: Request<Body>| {
            let requests = Arc::clone(&requests);
            async move {
                assert_eq!(request.uri().path(), "/v1/chat/completions");
                let body = collect_json(request.into_body()).await;
                requests.lock().unwrap().push(body);
                Ok::<_, Infallible>(Response::new(Full::new(Bytes::from_static(
                    br#"{"id":"chat_1","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"previous answer"},"finish_reason":"stop"}]}"#,
                ))))
            }
        }
    });
    let ingress = IngressLayer::new(translator.clone())
        .with_responses_store(ResponsesStore::new(8, 64 * 1024))
        .layer(
            ClientLayer::new()
                .with_translator(translator)
                .default_upstream(Upstream::new(
                    Protocol::ChatCompletions,
                    "https://example.test".parse().unwrap(),
                ))
                .layer(transport),
        );
    let response = ingress
        .clone()
        .oneshot(scoped(
            "alice",
            post_json("/v1/responses", &json!({"model":"m","input":"first"})),
        ))
        .await
        .unwrap();
    let original = collect_json(response.into_body()).await;
    let id = original["id"].as_str().unwrap();
    let uri = format!("/v1/responses/{id}");
    let resource_response = ingress
        .clone()
        .oneshot(resource_request(Method::GET, &uri, "alice"))
        .await
        .unwrap();
    assert_eq!(collect_json(resource_response.into_body()).await["id"], id);
    let resource_response = ingress
        .clone()
        .oneshot(resource_request(Method::GET, &uri, "bob"))
        .await
        .unwrap();
    assert_eq!(resource_response.status(), StatusCode::NOT_FOUND);

    let continuation =
        json!({"model":"m","previous_response_id":id,"input":"follow-up","store":false});
    let response = ingress
        .clone()
        .oneshot(scoped("alice", post_json("/v1/responses", &continuation)))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let unstored = collect_json(response.into_body()).await;
    let get = Request::get(format!(
        "/v1/responses/{}",
        unstored["id"].as_str().unwrap()
    ))
    .body(Full::new(Bytes::new()))
    .unwrap();
    let response = ingress.clone().oneshot(scoped("alice", get)).await.unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    {
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        let history = requests[1]["messages"].as_array().unwrap();
        assert_eq!(
            history
                .iter()
                .map(|message| message["content"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["first", "previous answer", "follow-up"]
        );
        assert!(requests[1].get("previous_response_id").is_none());
        drop(requests);
    }
    let response = ingress
        .clone()
        .oneshot(resource_request(Method::DELETE, &uri, "alice"))
        .await
        .unwrap();
    assert_eq!(collect_json(response.into_body()).await["deleted"], true);
    let response = ingress
        .oneshot(resource_request(Method::GET, &uri, "alice"))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn retained_stream_resource_keeps_its_item_id() {
    let translator = Translator::default();
    let transport = service_fn(|_: Request<Body>| async move {
        let body = sse_frames(&[json!({"id":"chat_1","model":"m","choices":[
            {"index":0,"delta":{"content":"streamed"},"finish_reason":"stop"}
        ]})]);
        Ok::<_, Infallible>(
            Response::builder()
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Full::new(Bytes::from(body)))
                .unwrap(),
        )
    });
    let ingress = IngressLayer::new(translator.clone())
        .with_responses_store(ResponsesStore::new(8, 64 * 1024))
        .layer(
            ClientLayer::new()
                .with_translator(translator)
                .default_upstream(Upstream::new(
                    Protocol::ChatCompletions,
                    "https://example.test".parse().unwrap(),
                ))
                .layer(transport),
        );
    let scope = ResponseScope::new("alice", "streaming");
    assert_eq!(scope.caller(), "alice");
    assert_eq!(scope.conversation(), "streaming");
    assert!(scope.is_valid());
    assert!(!ResponseScope::new("", "streaming").is_valid());
    let mut request = post_json(
        "/v1/responses",
        &json!({"model":"m","input":"hi","stream":true}),
    );
    request.extensions_mut().insert(scope.clone());
    let response = ingress.clone().oneshot(request).await.unwrap();
    let data = response.into_body().collect().await.unwrap().to_bytes();
    let frames = sse_json(&data).await;
    let terminal = &frames.last().unwrap()["response"];
    let id = terminal["id"].as_str().unwrap();
    let mut request = Request::get(format!("/v1/responses/{id}"))
        .body(Full::new(Bytes::new()))
        .unwrap();
    request.extensions_mut().insert(scope);
    let response = ingress.oneshot(request).await.unwrap();
    let resource = collect_json(response.into_body()).await;
    assert_eq!(resource["output"], terminal["output"]);
}

#[tokio::test]
async fn responses_websocket_turn_is_available_in_the_scoped_store() {
    let socket = ResponsesSocket::new(32 * 1024);
    let mut upgrade = Request::get("/v1/responses").body(()).unwrap();
    upgrade
        .extensions_mut()
        .insert(ResponseScope::new("alice", "socket"));
    let request = socket
        .turn(
            upgrade.into_parts().0,
            br#"{"type":"response.create","model":"m","input":"hello"}"#,
        )
        .unwrap();
    let ingress = IngressLayer::new(Translator::default())
        .with_responses_store(ResponsesStore::new(8, 64 * 1024))
        .layer(service_fn(
            |request: Request<mpx_protocol::ModelRequest>| async move {
                assert!(request.body().stream);
                assert!(request.extensions().get::<ResponseScope>().is_some());
                let response = mpx_protocol::ModelResponse::builder()
                    .id("provider-response")
                    .model("m")
                    .content(vec![mpx_protocol::ContentBlock::text("hello")])
                    .build();
                Ok::<_, Infallible>(Response::new(mpx_protocol::ModelResponseBody::Complete(
                    response,
                )))
            },
        ));
    let response = ingress.clone().oneshot(request).await.unwrap();
    let frames: Vec<_> = socket.frames(response).try_collect().await.unwrap();
    let terminal: Value = serde_json::from_slice(frames.last().unwrap()).unwrap();
    assert_eq!(terminal["type"], "response.completed");
    let id = terminal["response"]["id"].as_str().unwrap();
    let mut get = Request::get(format!("/v1/responses/{id}"))
        .body(Full::new(Bytes::new()))
        .unwrap();
    get.extensions_mut()
        .insert(ResponseScope::new("alice", "socket"));
    let resource = ingress.oneshot(get).await.unwrap();
    assert_eq!(collect_json(resource.into_body()).await["id"], id);
}

fn socket_ingress(
    calls: Arc<Mutex<Vec<mpx_protocol::ModelRequest>>>,
) -> impl tower::Service<
    Request<Body>,
    Response = Response<Body>,
    Error = mpx_protocol::BoxError,
    Future = impl Send,
> + Clone {
    IngressLayer::new(Translator::default())
        .with_responses_store(ResponsesStore::new(8, 64 * 1024))
        .layer(service_fn(
            move |request: Request<mpx_protocol::ModelRequest>| {
                let calls = Arc::clone(&calls);
                async move {
                    calls.lock().unwrap().push(request.body().clone());
                    let response = mpx_protocol::ModelResponse::builder()
                        .id("provider-response")
                        .model("m")
                        .content(vec![mpx_protocol::ContentBlock::text("answer")])
                        .build();
                    Ok::<_, Infallible>(Response::new(mpx_protocol::ModelResponseBody::Complete(
                        response,
                    )))
                }
            },
        ))
}

fn socket_turn(socket: ResponsesSocket, uri: &str, frame: &Value) -> Request<Body> {
    let mut upgrade = Request::get(uri).body(()).unwrap();
    upgrade
        .extensions_mut()
        .insert(ResponseScope::new("alice", "socket"));
    socket
        .turn(upgrade.into_parts().0, frame.to_string().as_bytes())
        .unwrap()
}

async fn socket_frames(socket: ResponsesSocket, response: Response<Body>) -> Vec<Value> {
    let frames: Vec<_> = socket.frames(response).try_collect().await.unwrap();
    frames
        .iter()
        .map(|frame| serde_json::from_slice(frame).unwrap())
        .collect()
}

#[tokio::test]
async fn responses_socket_warmup_is_local_and_unstored_turns_continue() {
    let socket = ResponsesSocket::new(32 * 1024);
    let calls = Arc::new(Mutex::new(Vec::new()));
    let ingress = socket_ingress(Arc::clone(&calls));
    let request = socket_turn(
        socket,
        "/proxy/v1/responses?tenant=a",
        &json!({"type":"response.create","model":"m","input":"context","generate":false,"store":false}),
    );
    assert_eq!(request.uri(), "/proxy/v1/responses?tenant=a");
    let response = ingress.clone().oneshot(request).await.unwrap();
    let frames = socket_frames(socket, response).await;
    let terminal = frames.last().unwrap();
    assert_eq!(terminal["type"], "response.completed");
    assert_eq!(terminal["response"]["output"], json!([]));
    assert!(calls.lock().unwrap().is_empty(), "a warmup calls no model");
    let warmup = terminal["response"]["id"].as_str().unwrap().to_owned();

    let request = socket_turn(
        socket,
        "/v1/responses",
        &json!({"type":"response.create","model":"m","input":"question","previous_response_id":warmup,"store":false}),
    );
    let response = ingress.clone().oneshot(request).await.unwrap();
    let frames = socket_frames(socket, response).await;
    let first = frames.last().unwrap()["response"]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let request = socket_turn(
        socket,
        "/v1/responses",
        &json!({"type":"response.create","model":"m","input":"again","previous_response_id":first,"store":false}),
    );
    let response = ingress.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let calls = std::mem::take(&mut *calls.lock().unwrap());
    assert_eq!(calls.len(), 2);
    assert!(
        calls[1]
            .extra
            .as_ref()
            .is_none_or(|extra| !extra.fields.contains_key("generate"))
    );
    let texts: Vec<_> = calls[1]
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .filter_map(|block| match block {
            mpx_protocol::ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, ["context", "question", "answer", "again"]);
}

#[tokio::test]
async fn responses_missing_previous_response_is_a_400_not_found_code() {
    let socket = ResponsesSocket::new(32 * 1024);
    let ingress = socket_ingress(Arc::new(Mutex::new(Vec::new())));
    let request = socket_turn(
        socket,
        "/v1/responses",
        &json!({"type":"response.create","model":"m","input":"x","previous_response_id":"resp_gone"}),
    );
    let response = ingress.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let error = collect_json(response.into_body()).await["error"].clone();
    assert_eq!(error["type"], "invalid_request_error");
    assert_eq!(error["code"], "previous_response_not_found");
    assert_eq!(error["param"], "previous_response_id");
}
