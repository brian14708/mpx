use std::{borrow::Cow, time::Duration};

use crate::trace::format_timestamp;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use http::StatusCode;
use mpx_store::{HttpExchange, HttpHeader, HttpMetadata, RawBody};
use serde_json::{Value, json};

pub(super) fn encode(
    exchange: HttpExchange,
    id: &str,
    attempt: Option<u32>,
) -> serde_json::Result<Vec<u8>> {
    let HttpExchange {
        mut event,
        raw,
        raw_omission,
    } = exchange;
    let raw = raw.unwrap_or_default();
    let http = &mut event.http;
    let request_headers = http.request_headers.take();
    let response_headers = http.response_headers.take();
    let request_headers_captured = request_headers.is_some();
    let response_headers_captured = response_headers.is_some();
    let request_headers = request_headers.unwrap_or_default();
    let response_headers = response_headers.unwrap_or_default();
    let version = http
        .version
        .as_ref()
        .map_or_else(String::new, |version| format!("HTTP/{version}"));
    let request = request_entry(http, &version, &request_headers, raw.request.as_ref());
    let response = response_entry(http, &version, &response_headers, raw.response.as_ref());

    let started_at =
        format_timestamp(event.started_at).unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_owned());
    let duration_ms = Duration::from_nanos(event.duration_ns).as_secs_f64() * 1_000.0;
    let mut har = json!({
        "log": {
            "version": "1.2",
            "creator": { "name": "MPX", "version": env!("CARGO_PKG_VERSION") },
            "entries": [{
                "startedDateTime": started_at,
                "time": duration_ms,
                "cache": {},
                "timings": {
                    "send": 0,
                    "wait": duration_ms,
                    "receive": 0,
                    "comment": "MPX measures the total elapsed time for this exchange."
                },
                "_mpx": {
                    "requestId": id,
                    "attemptOrdinal": attempt,
                    "event": event,
                    "headerValueEncoding": "iso-8859-1",
                    "requestHeadersCaptured": request_headers_captured,
                    "responseHeadersCaptured": response_headers_captured,
                    "requestBodyComplete": raw.request.map(|body| body.complete),
                    "responseBodyComplete": raw.response.map(|body| body.complete),
                    "rawOmission": raw_omission,
                }
            }]
        }
    });
    let entry = &mut har["log"]["entries"][0];
    entry["request"] = request;
    entry["response"] = response;
    serde_json::to_vec_pretty(&har)
}

fn request_entry(
    http: &HttpMetadata,
    version: &str,
    headers: &[HttpHeader],
    body: Option<&RawBody>,
) -> Value {
    let mut request = json!({
        "method": http.method.as_deref().unwrap_or(""),
        "url": request_url(http),
        "httpVersion": version,
        "headers": headers,
        "cookies": [],
        "queryString": [],
        "headersSize": -1,
        "bodySize": body_size(body),
    });
    if let Some(body) = body {
        let (text, encoded) = body_text(body);
        let mut post_data = json!({
            "mimeType": mime_type(&http.request_content_types),
            "text": null,
        });
        post_data["text"] = Value::String(text.into_owned());
        if encoded {
            post_data["_encoding"] = json!("base64");
        }
        request["postData"] = post_data;
    }
    request
}

fn response_entry(
    http: &HttpMetadata,
    version: &str,
    headers: &[HttpHeader],
    body: Option<&RawBody>,
) -> Value {
    let mut content = json!({
        "size": body.map_or(0, |body| body.bytes.len()),
        "mimeType": mime_type(&http.response_content_types),
    });
    if let Some(body) = body {
        let (text, encoded) = body_text(body);
        content["text"] = Value::String(text.into_owned());
        if encoded {
            content["encoding"] = json!("base64");
        }
    }
    let status = http
        .status
        .and_then(|status| StatusCode::from_u16(status).ok());
    let redirect = status
        .filter(StatusCode::is_redirection)
        .and_then(|_| headers.iter().find(|header| header.name == "location"))
        .map_or("", |header| header.value.as_str());
    let mut response = json!({
        "status": http.status.unwrap_or(0),
        "statusText": status.and_then(|status| status.canonical_reason()).unwrap_or(""),
        "httpVersion": version,
        "headers": headers,
        "cookies": [],
        "redirectURL": redirect,
        "headersSize": -1,
        "bodySize": body_size(body),
    });
    response["content"] = content;
    response
}

fn request_url(http: &HttpMetadata) -> String {
    let target = http.url.as_deref().unwrap_or_default();
    if target.starts_with("http://") || target.starts_with("https://") {
        return target.to_owned();
    }
    let path = if target.starts_with('/') { target } else { "/" };
    if let (Some(scheme), Some(host)) = (&http.scheme, &http.host) {
        format!("{scheme}://{host}{path}")
    } else {
        format!("http://unknown.invalid{path}")
    }
}

fn mime_type(content_types: &[String]) -> &str {
    content_types
        .first()
        .map_or("application/octet-stream", String::as_str)
}

fn body_size(body: Option<&RawBody>) -> i64 {
    body.filter(|body| body.complete)
        .and_then(|body| i64::try_from(body.bytes.len()).ok())
        .unwrap_or(-1)
}

fn body_text(body: &RawBody) -> (Cow<'_, str>, bool) {
    std::str::from_utf8(&body.bytes).map_or_else(
        |_| (Cow::Owned(STANDARD.encode(&body.bytes)), true),
        |text| (Cow::Borrowed(text), false),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mpx_store::{Event, RawExchange};

    #[test]
    fn har_preserves_binary_bodies_and_incomplete_capture() {
        let event: Event = serde_json::from_value(json!({
            "started_at": 1_000_000_000,
            "observed_at": 1_002_000_000,
            "duration_ns": 2_000_000,
            "outcome": "interrupted",
            "streaming": false,
            "usage": {},
            "http": {
                "method": "POST",
                "scheme": "https",
                "host": "gateway.example",
                "url": "/capture",
                "version": "1.1",
                "status": 200,
                "response_content_types": ["application/octet-stream"],
                "request_headers": [
                    {"name": "x-repeat", "value": "first"},
                    {"name": "x-repeat", "value": "second"}
                ]
            }
        }))
        .unwrap();
        let exchange = HttpExchange {
            event,
            raw: Some(RawExchange {
                request: Some(RawBody {
                    bytes: vec![0xff],
                    complete: true,
                }),
                response: Some(RawBody {
                    bytes: vec![0xff, 0],
                    complete: false,
                }),
            }),
            raw_omission: None,
        };
        let har: Value =
            serde_json::from_slice(&encode(exchange, "test", Some(1)).unwrap()).unwrap();
        let entry = &har["log"]["entries"][0];
        assert_eq!(entry["request"]["url"], "https://gateway.example/capture");
        assert_eq!(entry["request"]["httpVersion"], "HTTP/1.1");
        assert_eq!(entry["request"]["headers"].as_array().unwrap().len(), 2);
        assert_eq!(entry["request"]["postData"]["_encoding"], "base64");
        assert_eq!(entry["request"]["postData"]["text"], "/w==");
        assert_eq!(entry["response"]["content"]["encoding"], "base64");
        assert_eq!(entry["response"]["content"]["text"], "/wA=");
        assert_eq!(entry["response"]["headers"], json!([]));
        assert_eq!(entry["response"]["bodySize"], -1);
        assert_eq!(entry["_mpx"]["responseBodyComplete"], false);
        assert_eq!(entry["_mpx"]["responseHeadersCaptured"], false);
        assert_eq!(entry["_mpx"]["attemptOrdinal"], 1);
        assert_eq!(entry["time"], entry["timings"]["wait"]);
    }
}
