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
use mpx_codec::{Endpoint, ModelCatalog, RequestExt as _, TokenCountPolicy, Transcoder};
use mpx_model::{ApiError, ApiErrorKind, ModelRequest, Protocol, capability::ModelCapabilities};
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

use crate::{
    OWNER,
    provider::{Target, client_catalog_provider},
    trace::price_bundle,
};

mod continuations;

type Gateway = BoxCloneSyncService<Request<Incoming>, Response<Body>, Infallible>;

#[expect(
    clippy::too_many_arguments,
    reason = "gateway construction accepts each independent runtime dependency directly"
)]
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
        .with_provider_and_webpki_roots(rustls::crypto::aws_lc_rs::default_provider())?
        .https_or_http()
        .enable_http1()
        .enable_http2()
        .wrap_connector(connector);
    let http = Client::builder(TokioExecutor::new()).build::<_, Body>(connector);
    let catalog_provider = catalog_provider.map(Arc::<str>::from);
    let upstream_protocol = target.upstream.protocol;
    let provider = target.provider;
    let (name, value) = target.credential;
    let transport = service_fn(move |mut request: Request<Body>| {
        request.headers_mut().insert(name.clone(), value.clone());
        StoreCapture::record_upstream_headers(&mut request);
        http.request(request)
    });
    let origins = continuations::Registry::new(protocol, &target.upstream);
    let response_scope = origins.as_ref().map(|r| r.scope().to_owned());
    let upstream_prefix = Arc::<str>::from(target.upstream.base_uri.path().trim_end_matches('/'));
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
        if let (Some(model), Some(protocol)) = (&model, upstream_protocol) {
            select_model(
                &mut request,
                model,
                &catalog.borrow(),
                catalog_provider.as_deref(),
                protocol,
            );
        }
        let pending = origins.as_ref().and_then(|r| r.prepare(&mut request));
        let response = client.clone().oneshot(request);
        let session = Arc::clone(&redirect_session);
        let prefix = Arc::clone(&upstream_prefix);
        async move {
            let mut response = response.await?;
            if let Some(pending) = pending {
                pending.observe(&mut response);
            }
            if !translated && matches!(response.body(), ResponseBody::Passthrough(_)) {
                rewrite_native_redirect(&mut response, &session, &prefix);
            }
            Ok::<_, mpx_tower::ServiceError>(response)
        }
    });
    let capture = store_capture(&session, recorder, pricing, scopes, response_scope);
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

/// Resolve each attempt against the original client model, even after a reroute.
fn select_model(
    request: &mut Request<ModelRequest>,
    model: &str,
    catalog: &Catalog,
    provider: Option<&str>,
    protocol: Protocol,
) {
    let client = request
        .context()
        .and_then(|context| context.client_context());
    let profile = if let (Some(provider), Some(client)) = (provider, client) {
        let source = client_catalog_provider(client.endpoint().protocol());
        catalog.model_capabilities_for_route(
            (source, client.request_model()),
            (provider, model),
            protocol,
        )
    } else {
        ModelCapabilities::for_protocol(protocol)
    };
    request.context_mut().set_model_capabilities(profile);
    if request.body().model != model {
        model.clone_into(&mut request.body_mut().model);
    }
}

fn rewrite_native_redirect<B>(response: &mut Response<B>, session: &str, prefix: &str) {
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
    // Upstream::apply adds the base path again on the redirected request.
    // Strip it only at a path segment boundary, preserving query and fragment.
    let suffix = reference
        .strip_prefix(prefix)
        .filter(|rest| rest.starts_with('/') || path == prefix)
        .unwrap_or(reference);
    let separator = if suffix.starts_with('/') { "" } else { "/" };
    if let Ok(mut rewritten) = HeaderValue::from_str(&format!("/{session}{separator}{suffix}")) {
        rewritten.set_sensitive(location.is_sensitive());
        *location = rewritten;
    }
}

fn store_capture(
    session: &Arc<str>,
    recorder: Recorder,
    pricing: watch::Receiver<Pricing>,
    scopes: Option<crate::otel::Scopes>,
    response_scope: Option<String>,
) -> StoreCapture {
    StoreCapture::from_sink(move |mut bundle| {
        if let (Some(call), Some(scope)) = (&mut bundle.call, &response_scope) {
            call.links.response_scope = Some(scope.clone());
        }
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
        let endpoint = match endpoint {
            Endpoint::ListModels { .. } => {
                parts.extensions.insert(discovery);
                Endpoint::ListModels { protocol }
            }
            Endpoint::GetModel { id, .. } => {
                parts.extensions.insert(discovery);
                Endpoint::GetModel { protocol, id }
            }
            Endpoint::Generate { .. }
            | Endpoint::ResponsesCompaction
            | Endpoint::CountTokens { .. }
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
    fn custom_routes_use_only_unambiguous_openrouter_profiles() {
        let catalog = Catalog::from_models_dev_json(
            br#"{
            "openai":{"models":{"deepseek-v4-pro":{
                "reasoning_options":[{"type":"effort","values":["low"]}]
            }}},
            "openrouter":{"models":{
                "deepseek/deepseek-v4-pro":{
                    "reasoning_options":[{"type":"effort","values":["none","high","xhigh"]}]
                },
                "deepseek/deepseek-v3.2":{"reasoning_options":[{"type":"toggle"}]},
                "a/shared":{"reasoning_options":[{"type":"effort","values":["low"]}]},
                "b/shared":{"reasoning_options":[{"type":"effort","values":["high"]}]}
            }}
        }"#,
        )
        .unwrap();
        let transcoder = Transcoder::default();
        let reasoning = json!({"effort":"disabled", "context":"all_turns"});
        let input =
            json!({"model":"client-model", "input":"hi", "reasoning":reasoning, "stream":true});
        let wire = Request::post("/v1/responses")
            .body(input.to_string())
            .unwrap();
        let protocol = Protocol::Responses;
        for (model, effort) in [
            ("deepseek-v4-pro", "high"),
            ("deepseek/deepseek-v4-pro", "high"),
            ("deepseek-v3.2", "disabled"),
            ("shared", "disabled"),
            ("other/deepseek-v4-pro", "disabled"),
            ("upstream-model", "disabled"),
        ] {
            let target = Target::resolve(
                protocol,
                Some(format!("openai/{model}").parse().unwrap()),
                Some("https://gateway.example/v1".into()),
                Some("CARGO_PKG_NAME".into()),
            )
            .unwrap();
            let mut request = transcoder.decode_json_request(wire.clone()).unwrap();
            select_model(
                &mut request,
                target.model.as_deref().unwrap(),
                &catalog,
                target.catalog_provider(),
                protocol,
            );
            let prepared = transcoder.encode_request(&request, protocol).unwrap();
            let output: serde_json::Value =
                serde_json::from_str(prepared.wire.body().get()).unwrap();
            assert_eq!(output["model"], model);
            assert_eq!(
                output["reasoning"],
                json!({"effort":effort, "context":"all_turns"}),
                "{model}"
            );
            assert_eq!(
                prepared.reply.diagnostics().is_empty(),
                effort == "disabled"
            );
        }
    }

    #[test]
    fn model_aliases_use_destination_efforts_and_reresolve_on_change() {
        use mpx_codec::LossPolicy;
        use serde_json::Value;

        let catalog = Catalog::from_models_dev_json(
            br#"{
            "openai":{"models":{"model-1.2":{}}},
            "openrouter":{"models":{
                "vendor/alias":{"canonical_model_id":"openai/model-1.2","temperature":false,
                    "reasoning_options":[{"type":"effort","values":["custom:light"]}]},
                "vendor/other":{"temperature":false,
                    "reasoning_options":[{"type":"effort","values":["low"]}]}
            }}
        }"#,
        )
        .unwrap();
        let transcoder = Transcoder::default();
        let strict = Transcoder::builder()
            .loss_policy(LossPolicy::Reject)
            .build();
        let input = json!({"model":"model-1-2-2026-12-04","input":"hi","temperature":0.25,
            "reasoning":{"effort":"high","summary":"hidden","context":"all_turns"}});
        let wire = Request::post("/v1/responses")
            .body(serde_json::value::to_raw_value(&input).unwrap())
            .unwrap();
        let mut request = transcoder.decode_request(wire).unwrap();
        let target = Protocol::Responses;
        let route = Some("openrouter");
        select_model(&mut request, "vendor/alias", &catalog, route, target);
        let prepared = transcoder.encode_request(&request, target).unwrap();
        let output: Value = serde_json::from_str(prepared.wire.body().get()).unwrap();
        assert_eq!(output["model"], "vendor/alias");
        assert_eq!(
            output["reasoning"],
            json!({"effort":"light","summary":"hidden","context":"all_turns"})
        );
        assert_eq!(output["temperature"], input["temperature"]);
        let diagnostics = prepared.reply.diagnostics().entries();
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].path, "reasoning.effort");
        assert!(diagnostics[0].message.contains("`light`"));
        assert_eq!(request.body().reasoning_effort_label(), Some("high"));

        select_model(&mut request, "vendor/other", &catalog, route, target);
        assert!(
            matches!(strict.encode_request(&request, target), Err(mpx_codec::Error::LossPolicy { message })
            if message.contains("reasoning.effort"))
        );
        select_model(&mut request, "vendor/alias", &catalog, route, target);
        let retry = transcoder.encode_request(&request, target).unwrap();
        assert_eq!(retry.wire.body().get(), prepared.wire.body().get());
        for provider in [route, None] {
            select_model(
                &mut request,
                "model-1-2-2026-12-04",
                &catalog,
                provider,
                target,
            );
            assert_eq!(
                request.context().unwrap().model_capabilities(),
                Some(&ModelCapabilities::for_protocol(target))
            );
            let prepared = transcoder.encode_request(&request, target).unwrap();
            let output: Value = serde_json::from_str(prepared.wire.body().get()).unwrap();
            assert_eq!(output["reasoning"]["effort"], "high");
            assert_eq!(output["temperature"], input["temperature"]);
        }
    }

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
            rewrite_native_redirect(&mut response, "session", "");
            assert_eq!(response.headers()[header::LOCATION], expected);
        }
    }

    #[test]
    fn redirect_strips_only_whole_upstream_path_segments() {
        for (location, expected) in [
            ("/proxy?redirect=1#top", "/session/?redirect=1#top"),
            ("/proxy/", "/session/"),
            ("/proxy2/files", "/session/proxy2/files"),
            ("/v1/files", "/session/v1/files"),
        ] {
            let mut response = Response::builder()
                .status(307)
                .header(header::LOCATION, location)
                .body(())
                .unwrap();
            rewrite_native_redirect(&mut response, "session", "/proxy");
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
                    "/proxy/v1/files/%2F?tag=fixture" => Response::builder()
                        .status(StatusCode::TEMPORARY_REDIRECT)
                        .header(header::LOCATION, "/proxy/v1/files/next?offset=1"),
                    "/proxy/v1/files/next?offset=1" => Response::builder().status(StatusCode::OK),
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
                    format!("http://{upstream_address}/proxy/").parse().unwrap(),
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
            Some(format!("http://{upstream_address}/proxy/v1/files/%2F").as_str())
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
