use mpx_tower::transport::{Body, HttpTranscoder as _};
use std::{convert::Infallible, sync::Arc, time::Duration};

use http::{HeaderValue, Method, Request, Response, Uri, header, uri::Scheme};
use hyper::{body::Incoming, server::conn::http1};
use hyper_rustls::HttpsConnectorBuilder;
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::{TokioExecutor, TokioIo},
    server::graceful::GracefulShutdown,
};
use mpx_catalog::{Catalog, Pricing};
use mpx_protocol::{
    ApiError, ApiErrorKind, Endpoint, ModelCatalog, ModelRequest, Operation, Protocol,
    RequestExt as _, TokenCountPolicy, Transcoder,
};
use mpx_store::Recorder;
use mpx_tower::{
    BoxError, CapturePath, CaptureProtocol, CaptureProvider, CaptureScope, ClientLayer,
    IngressLayer, Passthrough, ResponseBody, StoreCapture,
};
use serde_json::json;
use subtle::ConstantTimeEq;
use tokio::{
    net::TcpListener,
    sync::{oneshot, watch},
    task::JoinSet,
    time::timeout,
};
use tower::{Layer, ServiceExt, service_fn, util::BoxCloneSyncService};

use crate::{OWNER, provider::Target, trace::price_bundle};

type Gateway = BoxCloneSyncService<Request<Incoming>, Response<Body>, Infallible>;

#[allow(clippy::too_many_arguments)]
pub(crate) fn build(
    target: Target,
    protocol: Protocol,
    token: &str,
    session: String,
    recorder: Recorder,
    catalog: watch::Receiver<Catalog>,
    pricing: watch::Receiver<Pricing>,
    scopes: Option<crate::otel::Scopes>,
) -> Result<Gateway, BoxError> {
    let mut token = HeaderValue::from_str(token)?;
    token.set_sensitive(true);
    let session = Arc::<str>::from(session);
    let catalog_provider = target.catalog_provider();
    let transcoder = Transcoder::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
        .messages_automatic_cache(
            target.upstream.protocol == Some(Protocol::Messages)
                && catalog_provider == Some("anthropic"),
        )
        .build();
    let mut connector = HttpConnector::new();
    connector.enforce_http(false);
    connector.set_connect_timeout(Some(Duration::from_secs(15)));
    let connector = HttpsConnectorBuilder::new()
        .with_webpki_roots()
        .https_or_http()
        .enable_http1()
        .enable_http2()
        .wrap_connector(connector);
    let http = Client::builder(TokioExecutor::new()).build::<_, Body>(connector);
    let catalog_route = catalog_provider
        .map(Arc::<str>::from)
        .zip(target.upstream.protocol);
    let provider = target.provider;
    let (name, value) = target.credential;
    let transport = service_fn(move |mut request: Request<Body>| {
        request.headers_mut().insert(name.clone(), value.clone());
        StoreCapture::record_upstream_headers(&mut request);
        http.request(request)
    });
    let client = ClientLayer::new()
        .with_transcoder(transcoder.clone())
        .default_upstream(target.upstream)
        .layer(transport);
    let model = target.model.map(Arc::<str>::from);
    let translated = model.is_some();
    let discovery = model.as_ref().map(|model| {
        ModelCatalog(vec![json!({"id": model.as_ref(), "object": "model",
            "owned_by": provider, "display_name": model.as_ref()})])
    });
    let redirect_session = Arc::clone(&session);
    let model_service = service_fn(move |mut request: Request<ModelRequest>| {
        if let Some(model) = &model
            && request.body().model != **model
        {
            model.as_ref().clone_into(&mut request.body_mut().model);
        }
        if let Some((provider, protocol)) = &catalog_route {
            let model = &request.body().model;
            let profile = catalog
                .borrow()
                .model_capabilities(provider, model, *protocol);
            request.context_mut().set_model_capabilities(profile);
        }
        let response = client.clone().oneshot(request);
        let session = Arc::clone(&redirect_session);
        async move {
            let mut response = response.await?;
            if !translated && matches!(response.body(), ResponseBody::Passthrough(_)) {
                rewrite_native_redirect(&mut response, &session);
            }
            Ok::<_, mpx_tower::ServiceError>(response)
        }
    });
    let capture = store_capture(&session, recorder, pricing, scopes);
    let ingress = IngressLayer::new(transcoder.clone())
        .stream_passthrough_requests()
        .with_store_capture(capture)
        .layer(model_service);
    Ok(BoxCloneSyncService::new(service_fn(move |request| {
        let prepared = prepare(
            request,
            &transcoder,
            protocol,
            &token,
            &session,
            discovery.clone(),
            provider,
        );
        let ingress = ingress.clone();
        let transcoder = transcoder.clone();
        async move {
            let response = match prepared {
                Ok(request) => ingress.oneshot(request).await.unwrap_or_else(|_| {
                    transcoder.encode_error(
                        protocol,
                        &ApiError::new(ApiErrorKind::Internal, "gateway request failed"),
                    )
                }),
                Err(error) => transcoder.encode_error(protocol, &error),
            };
            Ok(response)
        }
    })))
}

fn rewrite_native_redirect<B>(response: &mut Response<B>, session: &str) {
    if !response.status().is_redirection() {
        return;
    }
    let Some(location) = response.headers_mut().get_mut(header::LOCATION) else {
        return;
    };
    let Ok(reference) = location.to_str() else {
        return;
    };
    let path = reference.split(['?', '#']).next().unwrap_or_default();
    if !path.starts_with('/')
        || path.starts_with("//")
        || path.contains('\\')
        || reference.bytes().any(|byte| byte.is_ascii_whitespace())
    {
        return;
    }
    if let Ok(mut rewritten) = HeaderValue::from_str(&format!("/{session}{reference}")) {
        rewritten.set_sensitive(location.is_sensitive());
        *location = rewritten;
    }
}

fn store_capture(
    session: &Arc<str>,
    recorder: Recorder,
    pricing: watch::Receiver<Pricing>,
    scopes: Option<crate::otel::Scopes>,
) -> StoreCapture {
    StoreCapture::from_sink(move |mut bundle| {
        if bundle.call.is_some()
            && let Some(scopes) = &scopes
            && let Some(key) = &bundle.request.conversation
        {
            let span = bundle
                .call
                .as_ref()
                .and_then(|c| c.links.trace)
                .or(bundle.request.event.trace)
                .and_then(|t| Some((t.trace_id, t.parent_span_id?)));
            scopes.send_if_modified(|index| index.record(&key.conversation, span));
        }
        price_bundle(&pricing.borrow(), &mut bundle);
        let _ = recorder.try_record(bundle);
    })
    .with_gateway_scheme(Scheme::HTTP)
    .with_fallback_session(Arc::clone(session))
}

fn prepare<B>(
    request: Request<B>,
    transcoder: &Transcoder,
    protocol: Protocol,
    token: &HeaderValue,
    session: &str,
    discovery: Option<ModelCatalog>,
    provider: &str,
) -> Result<Request<B>, ApiError> {
    let (mut parts, body) = request.into_parts();
    let supplied = if protocol == Protocol::GenerateContent {
        parts
            .headers
            .get("x-goog-api-key")
            .map(HeaderValue::as_bytes)
    } else {
        parts
            .headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "))
    };
    if !supplied.is_some_and(|value| bool::from(value.ct_eq(token.as_bytes()))) {
        return Err(ApiError::new(
            ApiErrorKind::Authentication,
            "invalid MPX gateway token",
        ));
    }
    if parts.method == Method::CONNECT
        || parts.headers.contains_key(header::UPGRADE)
        || parts.uri.scheme().is_some()
        || parts.uri.authority().is_some()
        || !parts.uri.path().starts_with('/')
    {
        return Err(unsupported_route());
    }
    let route = parts
        .uri
        .path_and_query()
        .and_then(|path| path.as_str().strip_prefix('/'))
        .and_then(|path| path.strip_prefix(session))
        .ok_or_else(unsupported_route)?;
    let capture_path = CapturePath::from_uri(&parts.uri);
    parts.uri = match route.as_bytes().first() {
        Some(b'/') => route.parse(),
        Some(b'?') => format!("/{route}").parse(),
        None => Ok(Uri::from_static("/")),
        _ => return Err(unsupported_route()),
    }
    .map_err(|_| unsupported_route())?;
    parts.extensions.insert(capture_path);

    parts.extensions.insert(CaptureScope {
        owner: OWNER.to_owned(),
        conversation: None,
    });
    parts
        .extensions
        .insert(CaptureProvider(provider.to_owned()));
    if let Some(discovery) = discovery {
        let endpoint = transcoder.detect(&parts).ok_or_else(unsupported_route)?;
        let endpoint = match endpoint.operation() {
            Some(operation @ (Operation::ListModels | Operation::GetModel { .. })) => {
                parts.extensions.insert(discovery);
                Endpoint::from(protocol).with_operation(operation.clone())
            }
            Some(Operation::Generate | Operation::CountTokens)
                if endpoint.protocol() == protocol =>
            {
                endpoint
            }
            _ => return Err(unsupported_route()),
        };
        parts.extensions.insert(endpoint);
    } else {
        parts.extensions.insert(CaptureProtocol(protocol));
        parts.extensions.insert(Passthrough);
    }
    Ok(Request::from_parts(parts, body))
}

fn unsupported_route() -> ApiError {
    ApiError::new(
        ApiErrorKind::InvalidRequest,
        "this operation is unavailable on the MPX gateway",
    )
}

pub(crate) async fn serve(
    listener: TcpListener,
    gateway: Gateway,
    mut stop: oneshot::Receiver<()>,
) -> std::io::Result<()> {
    let graceful = GracefulShutdown::new();
    let mut connections = JoinSet::new();
    let result = loop {
        tokio::select! {
            biased;
            _ = &mut stop => break Ok(()),
            Some(_) = connections.join_next() => {},
            accepted = listener.accept() => match accepted {
                Ok((socket, _)) => {
                    let gateway = gateway.clone();
                    let service = hyper::service::service_fn(move |request| gateway.clone().oneshot(request));
                    let connection = http1::Builder::new().serve_connection(TokioIo::new(socket), service);
                    let connection = graceful.watch(connection);
                    connections.spawn(async move {
                        let _ = connection.await;
                    });
                }
                Err(error) => break Err(error),
            }
        }
    };
    drop(listener);
    if timeout(Duration::from_secs(5), graceful.shutdown())
        .await
        .is_err()
    {
        connections.shutdown().await;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_only_root_relative_redirect_locations() {
        use http::StatusCode;

        for (status, location, expected) in [
            (
                StatusCode::TEMPORARY_REDIRECT,
                "/v1/files/%2F?tag=a&tag=b#result",
                "/session/v1/files/%2F?tag=a&tag=b#result",
            ),
            (StatusCode::FOUND, "/", "/session/"),
            (StatusCode::CREATED, "/v1/files", "/v1/files"),
            (
                StatusCode::FOUND,
                "https://external.example/v1/files",
                "https://external.example/v1/files",
            ),
            (
                StatusCode::FOUND,
                "//external.example/v1/files",
                "//external.example/v1/files",
            ),
            (
                StatusCode::FOUND,
                "/\\external.example",
                "/\\external.example",
            ),
            (StatusCode::FOUND, "next?tag=a", "next?tag=a"),
            (StatusCode::FOUND, "?tag=a", "?tag=a"),
            (StatusCode::FOUND, "#result", "#result"),
        ] {
            let mut response = Response::builder()
                .status(status)
                .header(header::LOCATION, location)
                .body(())
                .unwrap();
            rewrite_native_redirect(&mut response, "session");
            assert_eq!(response.headers()[header::LOCATION], expected);
        }
    }

    #[tokio::test]
    async fn native_redirects_and_capture_keep_the_client_path_separate_from_dispatch() {
        use http::StatusCode;
        use http_body_util::{BodyExt, Empty};
        use mpx_store::{RecorderConfig, RequestQuery, Sqlite, StoreBackend};
        use mpx_tower::Upstream;

        let upstream = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let upstream_address = upstream.local_addr().unwrap();
        let upstream_task = tokio::spawn(async move {
            let (socket, _) = upstream.accept().await.unwrap();
            let service = hyper::service::service_fn(|request: Request<Incoming>| async move {
                assert_eq!(request.headers()[header::AUTHORIZATION], "Bearer upstream");
                let response = match request.uri().path_and_query().unwrap().as_str() {
                    "/v1/files/%2F?tag=fixture" => Response::builder()
                        .status(StatusCode::TEMPORARY_REDIRECT)
                        .header(header::LOCATION, "/v1/files/next?offset=1"),
                    "/v1/files/next?offset=1" => Response::builder().status(StatusCode::OK),
                    other => panic!("unexpected upstream target: {other}"),
                };
                Ok::<_, Infallible>(response.body(Empty::<bytes::Bytes>::new()).unwrap())
            });
            http1::Builder::new()
                .serve_connection(TokioIo::new(socket), service)
                .await
                .unwrap();
        });
        let db_dir = tempfile::tempdir().unwrap();
        let database = Sqlite::open(db_dir.path().join("traces.db")).await.unwrap();
        let recorder = Recorder::new(database.clone(), RecorderConfig::default()).unwrap();
        let (_pricing, prices) = watch::channel(Pricing::default());
        let (_catalog, capabilities) = watch::channel(Catalog::default());
        let gateway = build(
            Target {
                upstream: Upstream::passthrough(
                    format!("http://{upstream_address}").parse().unwrap(),
                ),
                provider: "openai",
                model: None,
                key_env: "OPENAI_API_KEY".to_owned(),
                credential: (
                    header::AUTHORIZATION,
                    HeaderValue::from_static("Bearer upstream"),
                ),
            },
            Protocol::Responses,
            "test",
            "session".to_owned(),
            recorder.clone(),
            capabilities,
            prices,
            None,
        )
        .unwrap();
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, shutdown) = oneshot::channel();
        let gateway_task = tokio::spawn(serve(listener, gateway, shutdown));
        let client = Client::builder(TokioExecutor::new()).build_http::<Empty<bytes::Bytes>>();
        let request = |path: &str| {
            Request::get(format!("http://{address}{path}"))
                .header(header::AUTHORIZATION, "Bearer test")
                .body(Empty::new())
                .unwrap()
        };
        let response = client
            .request(request(
                "/session/v1/files/%2F?tag=fixture&key=never-captured",
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TEMPORARY_REDIRECT);
        let location = response.headers()[header::LOCATION]
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(location, "/session/v1/files/next?offset=1");
        response.into_body().collect().await.unwrap();
        let response = client.request(request(&location)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        response.into_body().collect().await.unwrap();
        drop(client);
        stop.send(()).unwrap();
        gateway_task.await.unwrap().unwrap();
        upstream_task.await.unwrap();
        assert_eq!(recorder.shutdown().await.committed, 2);

        let bundles = database
            .bundles(OWNER, RequestQuery::default())
            .await
            .unwrap();
        let redirect = bundles
            .iter()
            .find(|bundle| bundle.request.event.http.status == Some(307))
            .unwrap();
        let inbound = &redirect.request.event.http;
        assert_eq!(inbound.url.as_deref(), Some("/session/v1/files/%2F"));
        assert_eq!(inbound.scheme.as_deref(), Some("http"));
        assert_eq!(inbound.host.as_deref(), Some(address.to_string().as_str()));
        let outbound = &redirect.attempts[0].event.http;
        assert_eq!(
            outbound.url.as_deref(),
            Some(format!("http://{upstream_address}/v1/files/%2F").as_str())
        );
    }

    #[test]
    fn compact_paths_use_responses_generation_in_model_mode() {
        let transcoder = Transcoder::default();
        let token = HeaderValue::from_static("test");
        for path in ["/v1/responses/compact", "/responses/compact"] {
            let request = || {
                Request::post(format!("/session{path}"))
                    .header(header::AUTHORIZATION, "Bearer test")
                    .body(())
                    .unwrap()
            };
            let routed = prepare(
                request(),
                &transcoder,
                Protocol::Responses,
                &token,
                "session",
                Some(ModelCatalog(vec![])),
                "openai",
            )
            .unwrap();
            let endpoint = routed.extensions().get::<Endpoint>().unwrap();
            assert!(endpoint.is_generation());
            assert!(endpoint.is_compaction());
            assert_eq!(routed.uri().path(), path);
            let request = prepare(
                request(),
                &transcoder,
                Protocol::Responses,
                &token,
                "session",
                None,
                "openai",
            )
            .unwrap();
            assert_eq!(request.uri().path(), path);
            assert!(request.extensions().get::<Passthrough>().is_some());
        }
    }

    #[test]
    fn gemini_gateway_authenticates_api_key_requests() {
        let transcoder = Transcoder::default();
        let token = HeaderValue::from_static("test");
        let path = "/v1beta/models/gemini:streamGenerateContent?alt=sse";
        let request = |path: &str, key: &str| {
            Request::post(path)
                .header("x-goog-api-key", key)
                .body(())
                .unwrap()
        };
        let prepare = |request| {
            prepare(
                request,
                &transcoder,
                Protocol::GenerateContent,
                &token,
                "session",
                None,
                "gemini",
            )
        };
        let prefixed_path = format!("/session{path}");
        let prepared = prepare(request(&prefixed_path, "test")).unwrap();
        assert_eq!(prepared.uri().path_and_query().unwrap().as_str(), path);
        for invalid in [path, &format!("/session-other{path}")] {
            assert_eq!(
                prepare(request(invalid, "test")).unwrap_err(),
                unsupported_route()
            );
        }
        assert_eq!(
            prepare(request("http://other.example/v1beta/models", "test")).unwrap_err(),
            unsupported_route()
        );
        assert!(matches!(
            prepare(request(&prefixed_path, "wrong")).unwrap_err().kind,
            ApiErrorKind::Authentication
        ));
    }
}
