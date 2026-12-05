use bytes::Bytes;
use http::header;
use mpx_store::{BodyAvailability, BodyPart, RawBody};
use serde::{Deserialize, Serialize};
use topcoat::{
    Result,
    context::{Cx, context},
    router::{
        content::Json,
        error::{bad_request, not_found},
        route,
    },
    view::{View, view},
};

use super::{Viewer, identifier, query, url};
use crate::OWNER;

mod har;

const PREVIEW_BYTES: usize = 64 * 1024;

#[derive(Debug, Deserialize)]
struct ExchangeQuery {
    id: String,
    attempt: Option<u32>,
    part: Option<Part>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Part {
    Request,
    Response,
}

impl Part {
    const fn name(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Response => "response",
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Request => "Request body",
            Self::Response => "Response body",
        }
    }

    async fn load(self, cx: &Cx, id: &str, attempt: Option<u32>) -> Result<RawBody> {
        let part = match self {
            Self::Request => BodyPart::Request,
            Self::Response => BodyPart::Response,
        };
        Ok(context::<Viewer>(cx)
            .store
            .exchange_body(OWNER, id, attempt, part)
            .await?
            .ok_or_else(not_found)?)
    }
}

#[route(GET "/download")]
pub(super) async fn download_exchange(
    cx: &Cx,
) -> Result<([(header::HeaderName, String); 2], Bytes)> {
    let ExchangeQuery { id, attempt, part } = query(cx)?;
    identifier(&id)?;
    let (media_type, filename, bytes) = if let Some(part) = part {
        let body = part.load(cx, &id, attempt).await?;
        (
            "application/octet-stream",
            format!("{}.bin", part.name()),
            body.bytes,
        )
    } else {
        let exchange = context::<Viewer>(cx)
            .store
            .request_exchange(OWNER, &id, attempt)
            .await?
            .ok_or_else(not_found)?;
        let bytes =
            tokio::task::spawn_blocking(move || har::encode(exchange, &id, attempt)).await??;
        (
            "application/json; charset=utf-8",
            har_filename(attempt),
            bytes,
        )
    };
    Ok((
        [
            (header::CONTENT_TYPE, media_type.to_owned()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{filename}\""),
            ),
        ],
        Bytes::from(bytes),
    ))
}

#[derive(Serialize)]
pub(super) struct BodyPreview {
    text: Option<String>,
    complete: bool,
    truncated: bool,
}

#[route(GET "/body-preview")]
pub(super) async fn body_preview(cx: &Cx) -> Result<Json<BodyPreview>> {
    let ExchangeQuery { id, attempt, part } = query(cx)?;
    let part = part.ok_or_else(|| bad_request("A body part is required."))?;
    identifier(&id)?;
    let body = part.load(cx, &id, attempt).await?;
    let truncated = body.bytes.len() > PREVIEW_BYTES;
    let prefix = &body.bytes[..body.bytes.len().min(PREVIEW_BYTES)];
    let text = match std::str::from_utf8(prefix) {
        Ok(text) => Some(text),
        Err(error) if error.error_len().is_none() && (truncated || !body.complete) => {
            std::str::from_utf8(&prefix[..error.valid_up_to()]).ok()
        }
        Err(_) => None,
    }
    .filter(|text| {
        !text
            .chars()
            .any(|ch| ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))
    });
    Ok(Json(BodyPreview {
        text: text.map(str::to_owned),
        complete: body.complete,
        truncated,
    }))
}

pub(super) fn body_disclosures(
    cx: &Cx,
    id: &str,
    attempt: Option<u32>,
    bodies: BodyAvailability,
) -> impl View + use<> {
    let bodies = [
        (bodies.request, Part::Request),
        (bodies.response, Part::Response),
    ]
    .into_iter()
    .filter(|(available, _)| *available)
    .map(|(_, part)| {
        (
            part.label(),
            exchange_url("/body-preview", id, attempt, Some(part)),
            exchange_url("/download", id, attempt, Some(part)),
        )
    })
    .collect::<Vec<_>>();
    let cx = cx.clone();
    view! {
        if !bodies.is_empty() {
            <div class="space-y-2">
                for (label, preview, download) in bodies {
                    <details class="disclosure" data-body-preview=(preview)>
                        <summary>(label)</summary>
                        <div class="disclosure-body">
                            <p class="section-meta" role="status" hidden="hidden"></p>
                            <pre class="payload rounded-md border whitespace-pre-wrap wrap-anywhere" role="region"
                                tabindex="0" aria-label=(label) hidden="hidden"></pre>
                            <a class="trace-link inline-flex min-h-10 items-center text-sm" href=(download) download="">
                                "Download captured bytes"
                            </a>
                        </div>
                    </details>
                }
            </div>
        }
    }
}

pub(super) fn download_link(cx: &Cx, id: &str, attempt: Option<u32>) -> impl View + use<> {
    let filename = har_filename(attempt);
    let href = exchange_url("/download", id, attempt, None);
    let cx = cx.clone();
    view! {
        <a class="button" href=(href) download=(filename)>"Download HAR"</a>
    }
}

fn exchange_url(path: &str, id: &str, attempt: Option<u32>, part: Option<Part>) -> String {
    let ordinal = attempt.map(|ordinal| ordinal.to_string());
    url(
        path,
        std::iter::once(("id", id))
            .chain(ordinal.as_deref().map(|ordinal| ("attempt", ordinal)))
            .chain(part.map(|part| ("part", part.name()))),
    )
}

fn har_filename(attempt: Option<u32>) -> String {
    attempt.map_or_else(
        || "gateway.har".to_owned(),
        |ordinal| format!("upstream-attempt-{}.har", u64::from(ordinal) + 1),
    )
}

#[cfg(test)]
mod tests {
    use http::{Request, StatusCode};
    use mpx_store::{RawExchange, Sqlite, StoreBackend as _};
    use serde_json::{Value, json};
    use topcoat::router::{Body, Router, to_bytes};

    use super::*;
    use crate::trace::web::{
        browse::tests::captured_prompt, detail::request_page, reuse::PromptCache,
    };

    #[tokio::test]
    async fn request_previews_load_captured_parts_on_demand() {
        let store = Sqlite::memory().unwrap();
        let mut bundle = captured_prompt("preview", 1, "hello", 5, None);
        let text = "<script>captured text</script>";
        let prefix = format!("{text}{}", "x".repeat(PREVIEW_BYTES - text.len() - 1));
        bundle.request.raw = Some(RawExchange {
            request: Some(RawBody {
                bytes: format!("{prefix}£").into_bytes(),
                complete: false,
            }),
            response: None,
        });
        bundle.attempts[0].raw = Some(RawExchange {
            request: None,
            response: Some(RawBody {
                bytes: vec![0, 255],
                complete: true,
            }),
        });
        store.ingest(vec![bundle]).await.unwrap();
        let router = Router::builder()
            .with(Viewer {
                store,
                prompt_cache: PromptCache::default(),
            })
            .page(request_page)
            .route(body_preview)
            .route(download_exchange)
            .build();
        let get = |uri| Request::get(uri).body(Body::empty()).unwrap();
        let page = router.handle(get("/request?id=preview")).await;
        assert_eq!(page.status(), StatusCode::OK);
        let html = to_bytes(page.into_body(), usize::MAX).await.unwrap();
        let html = str::from_utf8(&html).unwrap();
        assert_eq!(html.matches("data-body-preview=").count(), 2);
        assert!(html.contains(r#"href="/session?id=session">View session</a>"#));
        assert!(!html.contains("captured text"));

        for (uri, expected) in [
            (
                "/body-preview?id=preview&part=request",
                json!({"text": prefix, "complete": false, "truncated": true}),
            ),
            (
                "/body-preview?id=preview&attempt=0&part=response",
                json!({"text": null, "complete": true, "truncated": false}),
            ),
        ] {
            let response = router.handle(get(uri)).await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), expected);
        }
        let missing = router
            .handle(get("/body-preview?id=preview&part=response"))
            .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        let binary = router
            .handle(get("/download?id=preview&attempt=0&part=response"))
            .await;
        assert_eq!(binary.status(), StatusCode::OK);
        assert_eq!(
            binary.headers()[header::CONTENT_TYPE],
            "application/octet-stream"
        );
        let bytes = to_bytes(binary.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&bytes[..], &[0, 255]);

        let har = router.handle(get("/download?id=preview&attempt=0")).await;
        assert_eq!(har.status(), StatusCode::OK);
        let bytes = to_bytes(har.into_body(), usize::MAX).await.unwrap();
        let har: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            har["log"]["entries"][0]["response"]["content"]["text"],
            "AP8="
        );
    }
}
