use std::{convert::Infallible, sync::Arc, time::Duration};

use http::{HeaderValue, Method, Request, Response, header, uri::Scheme};
use hyper::{body::Incoming, server::conn::http1};
use hyper_rustls::HttpsConnectorBuilder;
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::{TokioExecutor, TokioIo},
    server::graceful::GracefulShutdown,
};
use mpx_protocol::{
    ApiError, ApiErrorKind, Body, BoxError, Endpoint, ModelCatalog, ModelRequest, Operation,
    Protocol, RequestExt, ResponseScope, ResponsesStore, TokenCountPolicy, Translator,
};
use mpx_store::{ConversationKey, Recorder};
use mpx_tower::{CaptureProvider, CaptureScope, ClientLayer, IngressLayer, StoreCapture};
use serde_json::json;
use subtle::ConstantTimeEq;
use tokio::{
    net::TcpListener,
    sync::{oneshot, watch},
    task::JoinSet,
    time::timeout,
};
use tower::{Layer, ServiceExt, service_fn, util::BoxCloneSyncService};

use crate::{OWNER, provider::Target};

type Gateway = BoxCloneSyncService<Request<Incoming>, Response<Body>, Infallible>;

pub(crate) fn build(
    target: Target,
    protocol: Protocol,
    token: &str,
    recorder: Recorder,
    pricing: watch::Receiver<crate::pricing::Pricing>,
) -> Result<Gateway, BoxError> {
    let mut token = HeaderValue::from_str(&format!("Bearer {token}"))?;
    token.set_sensitive(true);
    let translator = Translator::builder()
        .token_count_policy(TokenCountPolicy::AllowEstimate)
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
    let (name, value) = target.credential;
    let transport = service_fn(move |mut request: Request<Body>| {
        request.headers_mut().insert(name.clone(), value.clone());
        StoreCapture::record_upstream_headers(&mut request);
        http.request(request)
    });
    let client = ClientLayer::new()
        .with_translator(translator.clone())
        .default_upstream(target.upstream)
        .layer(transport);
    let model = target.model.map(Arc::<str>::from);
    let translated = model.is_some();
    let catalog = model.as_ref().map(|model| {
        ModelCatalog(vec![json!({"id": model.as_ref(), "object": "model",
            "owned_by": target.provider, "display_name": model.as_ref()})])
    });
    let model_service = service_fn(move |mut request: Request<ModelRequest>| {
        if let Some(model) = &model
            && request.body().model != **model
        {
            model.as_ref().clone_into(&mut request.body_mut().model);
            request.context_mut().disable_replay();
        }
        client.clone().oneshot(request)
    });
    let capture = StoreCapture::from_sink(move |mut bundle| {
        pricing.borrow().price_bundle(&mut bundle);
        let _ = recorder.try_record(bundle);
    })
    .with_gateway_scheme(Scheme::HTTP);
    let mut ingress = IngressLayer::new(translator.clone())
        .stream_passthrough_requests()
        .with_store_capture(capture);
    if translated && protocol == Protocol::Responses {
        ingress = ingress
            .with_responses_store(ResponsesStore::new(256, usize::MAX))
            .with_response_scope_resolver(|request| {
                // `prepare` authenticates every request before it can reach ingress.
                request
                    .body()
                    .session_id
                    .as_deref()
                    .map(|session| ResponseScope::new(OWNER, session))
            });
    }
    let ingress = ingress.layer(model_service);
    Ok(BoxCloneSyncService::new(service_fn(move |request| {
        let ingress = ingress.clone();
        let translator = translator.clone();
        let catalog = catalog.clone();
        let token = token.clone();
        async move {
            let prepared = prepare(
                request,
                &translator,
                protocol,
                &token,
                catalog,
                target.provider,
            );
            let response = match prepared {
                Ok(request) => ingress.oneshot(request).await.unwrap_or_else(|_| {
                    translator.encode_error(
                        protocol,
                        &ApiError::new(ApiErrorKind::Internal, "gateway request failed"),
                    )
                }),
                Err(error) => translator.encode_error(protocol, &error),
            };
            Ok(response)
        }
    })))
}

fn prepare<B>(
    request: Request<B>,
    translator: &Translator,
    protocol: Protocol,
    token: &HeaderValue,
    catalog: Option<ModelCatalog>,
    provider: &str,
) -> Result<Request<B>, ApiError> {
    let (mut parts, body) = request.into_parts();
    if !parts
        .headers
        .get(header::AUTHORIZATION)
        .is_some_and(|value| bool::from(value.as_bytes().ct_eq(token.as_bytes())))
    {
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

    let conversation = if catalog.is_none() {
        translator
            .session_id_from_headers(protocol, &parts.headers)
            .ok()
            .flatten()
            .and_then(|session| ConversationKey::from_session(OWNER, &session))
    } else {
        None
    };
    parts.extensions.insert(CaptureScope {
        owner: OWNER.to_owned(),
        conversation,
    });
    parts
        .extensions
        .insert(CaptureProvider(provider.to_owned()));
    if let Some(catalog) = catalog {
        let endpoint = translator
            .detect(&parts)
            .map_err(|error| error.to_api_error())?;
        let endpoint = match endpoint.operation() {
            Operation::ListModels | Operation::GetModel { .. } => {
                parts.extensions.insert(catalog);
                Endpoint::from(protocol)
                    .with_operation(endpoint.operation().clone())
                    .map_err(|error| error.to_api_error())?
            }
            Operation::Generate
            | Operation::CountTokens
            | Operation::GetResponse { .. }
            | Operation::DeleteResponse { .. }
                if endpoint.protocol() == protocol =>
            {
                endpoint
            }
            _ => return Err(unsupported_route()),
        };
        if matches!(
            endpoint.operation(),
            Operation::GetResponse { .. } | Operation::DeleteResponse { .. }
        ) && let Some(session) = translator
            .session_id_from_headers(protocol, &parts.headers)
            .map_err(|error| error.to_api_error())?
        {
            parts.extensions.insert(ResponseScope::new(OWNER, session));
        }
        parts.extensions.insert(endpoint);
    } else {
        parts
            .extensions
            .insert(Endpoint::from(Protocol::Passthrough));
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
    fn compact_paths_are_available_only_via_native_passthrough() {
        let translator = Translator::default();
        let token = HeaderValue::from_static("Bearer test");
        for path in ["/v1/responses/compact", "/responses/compact"] {
            let request = || {
                Request::post(path)
                    .header(header::AUTHORIZATION, token.clone())
                    .body(())
                    .unwrap()
            };
            let error = prepare(
                request(),
                &translator,
                Protocol::Responses,
                &token,
                Some(ModelCatalog(vec![])),
                "openai",
            )
            .unwrap_err();
            assert_eq!(error, unsupported_route());
            let request = prepare(
                request(),
                &translator,
                Protocol::Responses,
                &token,
                None,
                "openai",
            )
            .unwrap();
            assert_eq!(request.uri().path(), path);
            assert_eq!(
                request.extensions().get::<Endpoint>().unwrap().protocol(),
                Protocol::Passthrough
            );
        }
    }
}
