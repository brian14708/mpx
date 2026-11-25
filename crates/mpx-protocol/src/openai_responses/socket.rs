use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use http::{Method, StatusCode, header, request::Parts};
use serde_json::{Map, Value, json};

use crate::{Body, Error, Protocol, Result};

/// JSON framing for hosting Responses turns over a WebSocket.
///
/// Pass the upgrade request's authenticated extensions to each turn. The
/// resulting request goes through the ordinary ingress, including routing,
/// policy, and continuation. The host owns the socket and drops the turn's
/// future or frame stream to cancel it when the socket closes.
///
/// Configure scoped retention on the ingress to support multi-turn replay.
/// A socket's turns are retained even when they say `store: false`, as
/// `OpenAI`'s socket keeps its conversation for the connection, and a
/// `generate: false` warmup is answered locally with an empty response that
/// a later turn can continue.
#[derive(Debug, Clone, Copy)]
pub struct ResponsesSocket {
    max_frame_bytes: usize,
}

/// Marks a request that arrived as a WebSocket turn.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SocketTurn {
    /// Whether the turn is a `generate: false` warmup.
    warmup: bool,
}

impl ResponsesSocket {
    /// Answers a socket's `generate: false` warmup without a model call.
    ///
    /// Its conversation is retained under the empty response's ID, which the
    /// next turn continues.
    #[must_use]
    pub fn warmup_response(
        request: &http::Request<crate::ModelRequest>,
    ) -> Option<http::Response<crate::ModelResponseBody>> {
        request
            .extensions()
            .get::<SocketTurn>()
            .filter(|turn| turn.warmup)?;
        let response = crate::ModelResponse::builder()
            .id(String::new())
            .model(request.body().model.clone())
            .stop_reason(crate::StopReason::EndTurn)
            .build();
        Some(http::Response::new(crate::ModelResponseBody::Complete(
            response,
        )))
    }

    /// Sets the maximum size of a WebSocket JSON frame.
    #[must_use]
    pub const fn new(max_frame_bytes: usize) -> Self {
        Self { max_frame_bytes }
    }

    /// Converts a `response.create` frame to the ingress's model POST.
    ///
    /// The upgrade request's path and query are kept, so routes mounted under
    /// a prefix serve the turn as they serve the upgrade.
    pub fn turn(&self, mut parts: Parts, frame: &[u8]) -> Result<http::Request<Body>> {
        if frame.len() > self.max_frame_bytes {
            return Err(Error::BodyTooLarge {
                limit: self.max_frame_bytes,
            });
        }
        let mut turn: Map<String, Value> = crate::json::from_slice(Protocol::Responses, frame)?;
        if crate::json::take_str(&mut turn, "type").as_deref() != Some("response.create") {
            return Err(Error::InvalidRequest {
                protocol: Protocol::Responses,
                message: "expected a response.create WebSocket frame".to_owned(),
            });
        }
        let warmup = crate::json::take_bool(&mut turn, "generate") == Some(false);
        turn.insert("stream".to_owned(), Value::Bool(true));
        let body = Bytes::from(Value::Object(turn).to_string());
        parts.method = Method::POST;
        if !parts.uri.path().ends_with("/responses") {
            let uri = parts.uri.query().map_or_else(
                || "/v1/responses".to_owned(),
                |query| format!("/v1/responses?{query}"),
            );
            parts.uri = http::Uri::try_from(uri).map_err(|error| Error::InvalidRequest {
                protocol: Protocol::Responses,
                message: error.to_string(),
            })?;
        }
        parts.extensions.insert(SocketTurn { warmup });
        crate::http_headers::strip_connection_headers(&mut parts.headers);
        parts.headers.remove(header::CONTENT_LENGTH);
        parts.headers.insert(
            header::CONTENT_TYPE,
            header::HeaderValue::from_static("application/json"),
        );
        parts.headers.insert(
            header::ACCEPT,
            header::HeaderValue::from_static("text/event-stream"),
        );
        Ok(http::Request::from_parts(
            parts,
            crate::translator::bytes_body(body),
        ))
    }

    /// Answers a `response.interrupt` frame.
    ///
    /// Returns `None` for any other frame. `in_flight` is the ID of the
    /// response the socket is streaming, if any. When the frame names it, or
    /// names none, the host must drop that turn's frame stream and send the
    /// returned frames: an acceptance and the response's end as interrupted,
    /// whose partial items Codex discards. Otherwise the returned frame says
    /// the interrupt failed and the turn goes on.
    #[must_use]
    pub fn interrupt(&self, frame: &[u8], in_flight: Option<&str>) -> Option<Vec<Bytes>> {
        let frame: Map<String, Value> = serde_json::from_slice(frame).ok()?;
        if frame.get("type").and_then(Value::as_str) != Some("response.interrupt") {
            return None;
        }
        let requested = frame
            .get("response_id")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let reply =
            |kind: &str, id: &str| Bytes::from(json!({"type":kind,"response_id":id}).to_string());
        Some(match in_flight {
            Some(id) if requested.is_empty() || requested == id => vec![
                reply("response.interrupt.accepted", id),
                Bytes::from(
                    json!({"type":"response.incomplete","response":{
                        "id":id,"object":"response","status":"incomplete",
                        "incomplete_details":{"reason":"interrupted"},"output":[]
                    }})
                    .to_string(),
                ),
            ],
            _ => vec![reply("response.interrupt.failed", requested)],
        })
    }

    /// Emits the Responses SSE payloads as standalone WebSocket JSON frames.
    ///
    /// Non-success HTTP responses become one WebSocket error frame.
    pub fn frames(
        &self,
        response: http::Response<Body>,
    ) -> impl Stream<Item = Result<Bytes>> + use<> {
        let limit = self.max_frame_bytes;
        async_stream::try_stream! {
            let (parts, body) = response.into_parts();
            if parts.status == StatusCode::OK {
                let snapshot = crate::sse::StreamSnapshot::new(Protocol::Responses);
                let mut events = std::pin::pin!(crate::sse::decode_sse(body, &snapshot, limit, limit));
                while let Some(event) = events.next().await {
                    let event = event.map_err(|error| Error::Body { message: error.to_string() })?;
                    if !event.data.is_empty() {
                        yield Bytes::from(event.data);
                    }
                }
            } else {
                let bytes = crate::translator::collect_upstream(body, limit).await?;
                let payload: Value = crate::json::from_slice(Protocol::Responses, &bytes)?;
                yield Bytes::from(json!({"type":"error","status":parts.status.as_u16(),"error":payload["error"]}).to_string());
            }
        }
    }
}
