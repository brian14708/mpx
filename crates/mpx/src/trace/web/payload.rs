use http::header;
use mpx_store::BodyPart;
use serde::{Deserialize, Serialize};
use topcoat::{
    Result,
    context::{Cx, context},
    router::{
        Body,
        error::{bad_request, not_found},
        route,
    },
};

use super::{Viewer, identifier, query, url};
use crate::OWNER;

const MAX_PREVIEW_BYTES: usize = 256 * 1024;

#[derive(Deserialize)]
struct BodyQuery {
    id: String,
    part: String,
    attempt: Option<u32>,
    #[serde(default)]
    download: Option<String>,
}

#[derive(Serialize)]
struct BodyPreview {
    complete: bool,
    bytes: usize,
    truncated: bool,
    kind: &'static str,
    text: String,
}

pub(super) fn body_url(
    request_id: &str,
    attempt: Option<u32>,
    part: &str,
    download: bool,
) -> String {
    let attempt_str = attempt.map(|a| a.to_string());
    let dl = download.then_some("1");
    url(
        "/api/body",
        [
            ("id", Some(request_id)),
            ("part", Some(part)),
            ("attempt", attempt_str.as_deref()),
            ("download", dl),
        ]
        .into_iter()
        .filter_map(|(k, v)| v.map(|v| (k, v))),
    )
}

#[route(GET "/api/body")]
pub(super) async fn body_endpoint(cx: &Cx) -> Result<http::Response<Body>> {
    let BodyQuery {
        id,
        part,
        attempt,
        download,
    } = query(cx)?;
    identifier(&id)?;
    let body_part = match part.as_str() {
        "request" => BodyPart::Request,
        "response" => BodyPart::Response,
        _ => return Err(bad_request("Invalid body part; expected request or response.").into()),
    };
    let raw = context::<Viewer>(cx)
        .store
        .exchange_body(OWNER, &id, attempt, body_part)
        .await?
        .ok_or_else(not_found)?;

    if download.as_deref() == Some("1") {
        let scope = attempt.map_or_else(|| "client".to_owned(), |n| format!("attempt-{n}"));
        let filename = format!("{id}-{scope}-{part}.bin");
        let safe_filename: String = filename
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        return Ok(http::Response::builder()
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .header(
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{safe_filename}\""),
            )
            .body(Body::from(raw.bytes))?);
    }

    let total_bytes = raw.bytes.len();
    let truncated = total_bytes > MAX_PREVIEW_BYTES;
    let slice = if truncated {
        &raw.bytes[..MAX_PREVIEW_BYTES]
    } else {
        raw.bytes.as_slice()
    };

    let (kind, text) = match std::str::from_utf8(slice) {
        Ok(utf8) => {
            if !truncated
                && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(utf8)
                && let Ok(pretty) = serde_json::to_string_pretty(&parsed)
            {
                ("json", pretty)
            } else {
                ("text", utf8.to_owned())
            }
        }
        Err(_) if truncated => {
            let valid_len = std::str::from_utf8(slice)
                .err()
                .map_or(slice.len(), |e| e.valid_up_to());
            if valid_len > 0 {
                (
                    "text",
                    String::from_utf8_lossy(&slice[..valid_len]).into_owned(),
                )
            } else {
                ("binary", format!("<binary payload, {total_bytes} bytes>"))
            }
        }
        Err(_) => ("binary", format!("<binary payload, {total_bytes} bytes>")),
    };

    let payload = serde_json::to_vec(&BodyPreview {
        complete: raw.complete,
        bytes: total_bytes,
        truncated,
        kind,
        text,
    })?;
    Ok(http::Response::builder()
        .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
        .body(Body::from(payload))?)
}
