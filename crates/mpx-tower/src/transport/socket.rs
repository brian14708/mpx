use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use http::{Method, StatusCode, header, request::Parts};
use serde_json::{Map, Value, json};

use mpx_codec::headers::strip_connection_headers;
use mpx_codec::{Error, Result};
use mpx_model::Protocol;

#[derive(Debug, Clone, Copy)]
struct SocketTurn {
    warmup: bool,
}

use super::{Body, bytes_body, collect_upstream, from_slice, sse};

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

impl ResponsesSocket {
    /// Answers a socket's `generate: false` warmup without calling a provider.
    #[must_use]
    pub fn warmup_response(
        request: &http::Request<mpx_model::ModelRequest>,
    ) -> Option<http::Response<mpx_codec::ModelResponseBody>> {
        request
            .extensions()
            .get::<SocketTurn>()
            .filter(|turn| turn.warmup)?;
        let response = mpx_model::ModelResponse::builder()
            .id(String::new())
            .model(request.body().model.clone())
            .stop_reason(mpx_model::StopReason::EndTurn)
            .build();
        Some(http::Response::new(mpx_codec::ModelResponseBody::Complete(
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
    ///
    /// # Errors
    /// Returns an error for an oversized frame, invalid JSON, or an unsupported turn.
    pub fn turn(&self, mut parts: Parts, frame: &[u8]) -> Result<http::Request<Body>> {
        if frame.len() > self.max_frame_bytes {
            return Err(Error::BodyTooLarge {
                limit: self.max_frame_bytes,
            });
        }
        let mut turn: Map<String, Value> = from_slice(Protocol::Responses, frame)?;
        if turn.remove("type").as_ref().and_then(Value::as_str) != Some("response.create") {
            return Err(Error::InvalidRequest {
                protocol: Some(Protocol::Responses),
                message: "expected a response.create WebSocket frame".to_owned(),
            });
        }
        let warmup = turn.remove("generate").as_ref().and_then(Value::as_bool) == Some(false);
        turn.insert("stream".to_owned(), Value::Bool(true));
        let body = Bytes::from(Value::Object(turn).to_string());
        parts.method = Method::POST;
        if !parts.uri.path().ends_with("/responses") {
            let uri = parts.uri.query().map_or_else(
                || "/v1/responses".to_owned(),
                |query| format!("/v1/responses?{query}"),
            );
            parts.uri = http::Uri::try_from(uri).map_err(|error| Error::InvalidRequest {
                protocol: Some(Protocol::Responses),
                message: error.to_string(),
            })?;
        }
        parts.extensions.insert(SocketTurn { warmup });
        strip_connection_headers(&mut parts.headers);
        parts.headers.remove(header::CONTENT_LENGTH);
        parts.headers.insert(
            header::CONTENT_TYPE,
            header::HeaderValue::from_static("application/json"),
        );
        parts.headers.insert(
            header::ACCEPT,
            header::HeaderValue::from_static("text/event-stream"),
        );
        Ok(http::Request::from_parts(parts, bytes_body(body)))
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
                let mut events = std::pin::pin!(sse::decode_sse(body, limit));
                while let Some(event) = events.next().await {
                    let event = event.map_err(|error| Error::Body { message: error.to_string() })?;
                    if !event.data.is_empty() {
                        yield Bytes::from(event.data);
                    }
                }
            } else {
                let bytes = collect_upstream(body, limit).await?;
                let payload: Value = from_slice(Protocol::Responses, &bytes)?;
                yield Bytes::from(json!({"type":"error","status":parts.status.as_u16(),"error":payload["error"]}).to_string());
            }
        }
    }
}
