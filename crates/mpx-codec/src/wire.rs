use std::fmt;

use futures_util::Stream;
use http::response::Parts;
use serde_json::value::RawValue;

use crate::{
    CodecContext, Result, SseEvent, SseEvents,
    codec::for_protocol,
    error::{classify_context_overflow, error_header_details},
};
use mpx_model::{ApiError, ModelResponse, Protocol};

/// A provider reply before decoding or after encoding, without HTTP framing.
pub enum WireResponseBody {
    /// A complete JSON payload, including a provider error on non-success status.
    Json(Box<RawValue>),
    /// An asynchronous stream of complete, unencoded SSE events.
    Sse(SseEvents),
}

impl WireResponseBody {
    /// Wraps parsed SSE events without collecting the stream.
    pub fn sse(events: impl Stream<Item = Result<SseEvent>> + Send + 'static) -> Self {
        Self::Sse(Box::pin(events))
    }
}

impl fmt::Debug for WireResponseBody {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(_) => formatter.debug_tuple("Json").finish_non_exhaustive(),
            Self::Sse(_) => formatter.debug_tuple("Sse").finish_non_exhaustive(),
        }
    }
}

/// Encodes an API error as JSON in the selected provider's format.
#[must_use]
pub fn encode_api_error(protocol: Protocol, error: &ApiError) -> http::Response<Box<RawValue>> {
    crate::transcoder::json_response(
        crate::http_status(error),
        for_protocol(protocol).encode_error(error),
    )
}

pub(crate) fn decode_error(protocol: Protocol, head: &Parts, raw: &RawValue) -> ApiError {
    let mut error = for_protocol(protocol).decode_error(head.status, raw);
    classify_context_overflow(&mut error, Some(head.status));
    error_header_details(&mut error, head);
    error
}

pub(crate) fn decode_complete(
    protocol: Protocol,
    raw: &RawValue,
    cx: &CodecContext,
) -> Result<ModelResponse> {
    let mut response = for_protocol(protocol).decode_response(raw, cx)?;
    response.protocol.get_or_insert(protocol);
    let has_tool_calls = crate::response::has_tool_calls(&response.content);
    response.stop_reason =
        crate::response::normalize_tool_stop_reason(response.stop_reason, has_tool_calls);
    if let Some(aliases) = &cx.tool_aliases {
        response.visit_blocks_mut(|block| aliases.restore(block));
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use futures_util::{TryStreamExt as _, stream};
    use http::{Request, Response};
    use serde_json::{Value, json, value::to_raw_value};

    use crate::Error;
    use crate::{
        ClientContext, EventStream, ModelResponseBody, RequestExt as _, Transcoder,
        WireResponseBody,
    };
    use mpx_model::{Block, Protocol, StreamEvent};

    #[test]
    fn borrowed_json_retains_the_same_model_and_client_context() {
        let transcoder = Transcoder::default();
        let input = r#" {"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}} "#;
        let request = || Request::post("/v1/chat/completions").header("x-session-id", "session");
        let owned = transcoder
            .decode_request(
                request()
                    .body(serde_json::from_str(input).unwrap())
                    .unwrap(),
            )
            .unwrap();
        let decoded = transcoder
            .decode_json_request(request().body(input.as_bytes()).unwrap())
            .unwrap();
        assert_eq!(decoded.body(), owned.body());
        assert_eq!(decoded.body().session_id.as_deref(), Some("session"));
        let client = decoded.context().unwrap().client_context().unwrap();
        assert!(client.include_usage());
        assert!(client.endpoint().stream());
        assert_eq!(client.request_model(), "m");
        assert!(matches!(
            transcoder.decode_json_request(request().body("bad JSON").unwrap()),
            Err(Error::Protocol {
                protocol: Protocol::ChatCompletions,
                ..
            })
        ));
    }

    async fn translate_frames(stream: bool) -> WireResponseBody {
        let request = Request::post("/v1/chat/completions")
            .body(
                to_raw_value(&json!({
                    "model":"m","messages":[{"role":"user","content":"hi"}],"stream":stream
                }))
                .unwrap(),
            )
            .unwrap();
        let transcoder = Transcoder::default();
        let decoded = transcoder.decode_request(request).unwrap();
        let prepared = transcoder
            .encode_request(&decoded, Protocol::Messages)
            .unwrap();
        let sent: Value = serde_json::from_str(prepared.wire.body().get()).unwrap();
        assert_eq!(sent["messages"][0]["content"][0]["text"], "hi");

        let frames = [
            (
                "message_start",
                json!({"message":{"id":"msg_1","model":"m","content":[]}}),
            ),
            (
                "content_block_start",
                json!({"index":0,"content_block":{"type":"text","text":"hello"}}),
            ),
            ("content_block_stop", json!({"index":0})),
            ("message_delta", json!({"delta":{"stop_reason":"end_turn"}})),
            ("message_stop", json!({})),
        ];
        let frames = stream::iter(
            frames
                .into_iter()
                .map(|(kind, value)| Ok(crate::sse::named(kind, value.to_string()))),
        );
        let decoded_reply = prepared
            .reply
            .decode_reply(Response::new(WireResponseBody::sse(frames)))
            .unwrap();
        let buffered = prepared.reply.buffer_stream(decoded_reply).await.unwrap();
        prepared.reply.encode_reply(buffered).unwrap().into_body()
    }

    #[tokio::test]
    async fn translates_raw_json_and_parsed_frames_without_http_bodies() {
        let WireResponseBody::Sse(frames) = translate_frames(true).await else {
            panic!("expected SSE frames")
        };
        let frames: Vec<_> = frames.try_collect().await.unwrap();
        assert!(frames.iter().any(|frame| frame.data.contains("hello")));
        assert_eq!(frames.last().unwrap().data, "[DONE]");
    }

    #[tokio::test]
    async fn buffers_frames_for_a_non_streaming_client() {
        let WireResponseBody::Json(raw) = translate_frames(false).await else {
            panic!("expected a buffered JSON reply")
        };
        let reply: Value = serde_json::from_str(raw.get()).unwrap();
        assert_eq!(reply["choices"][0]["message"]["content"], "hello");
    }

    #[tokio::test]
    async fn buffering_parsed_events_requires_a_terminal_event() {
        let events = EventStream::from_events(vec![StreamEvent::BlockStart {
            index: 0,
            block: Block::text("partial reply"),
        }]);
        let response = Transcoder::default()
            .buffer_stream(
                Response::new(ModelResponseBody::Stream(events)),
                &ClientContext::new(Protocol::ChatCompletions),
            )
            .await;
        assert!(matches!(response, Err(error) if error.is_interrupted()));
    }

    #[tokio::test]
    async fn buffered_stream_limit_includes_metadata_on_parsed_events() {
        use mpx_model::{BlockDelta, Extensions, StopReason, Usage};

        let transcoder = Transcoder::builder().max_response_bytes(512).build();
        let client = ClientContext::new(Protocol::Responses);
        let metadata =
            Extensions::from_wire_fields(Protocol::Responses, [("extra", "x".repeat(1024))]);
        for event in [
            StreamEvent::BlockDelta {
                index: 0,
                delta: BlockDelta::SummaryPart {
                    index: 0,
                    text: String::new(),
                    extensions: metadata.clone(),
                },
            },
            StreamEvent::UsageUpdate {
                usage: Usage::builder().extensions(metadata).build(),
            },
            StreamEvent::ResponseId {
                id: "x".repeat(1024).into(),
            },
        ] {
            let events = EventStream::from_events([
                event,
                StreamEvent::MessageStop {
                    stop_reason: StopReason::EndTurn.into(),
                },
            ]);
            let result = transcoder
                .buffer_stream(Response::new(ModelResponseBody::Stream(events)), &client)
                .await;
            assert!(
                matches!(result, Err(Error::Body { message }) if message.contains("512-byte limit"))
            );
        }
    }
}
