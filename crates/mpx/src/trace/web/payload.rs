use bytes::Bytes;
use http::header;
use serde::Deserialize;
use topcoat::{
    Result,
    context::{Cx, context},
    router::{error::not_found, route},
    view::{View, view},
};

use super::{Viewer, identifier, query, url};
use crate::OWNER;

mod har;

#[derive(Debug, Deserialize)]
struct DownloadQuery {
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

#[route(GET "/download")]
pub(super) async fn download_exchange(
    cx: &Cx,
) -> Result<([(header::HeaderName, String); 2], Bytes)> {
    let DownloadQuery { id, attempt, part } = query(cx)?;
    identifier(&id)?;
    let exchange = context::<Viewer>(cx)
        .store
        .request_exchange(OWNER, &id, attempt)
        .await?
        .ok_or_else(not_found)?;
    let (media_type, filename, bytes) = if let Some(part) = part {
        let raw = exchange.raw.ok_or_else(not_found)?;
        let (body, filename) = match part {
            Part::Request => (raw.request, "request.bin"),
            Part::Response => (raw.response, "response.bin"),
        };
        let body = body.ok_or_else(not_found)?;
        ("application/octet-stream", filename.to_owned(), body.bytes)
    } else {
        (
            "application/json; charset=utf-8",
            har_filename(attempt),
            har::encode(exchange, &id, attempt)?,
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

pub(super) fn download_link(cx: &Cx, id: &str, attempt: Option<u32>) -> impl View + use<> {
    let filename = har_filename(attempt);
    let ordinal = attempt.map(|ordinal| ordinal.to_string());
    let href = url(
        "/download",
        std::iter::once(("id", id)).chain(ordinal.as_deref().map(|ordinal| ("attempt", ordinal))),
    );
    let cx = cx.clone();
    view! {
        <a class="button" href=(href) download=(filename)>"Download HAR"</a>
    }
}

fn har_filename(attempt: Option<u32>) -> String {
    attempt.map_or_else(
        || "gateway.har".to_owned(),
        |ordinal| format!("upstream-attempt-{}.har", u64::from(ordinal) + 1),
    )
}
