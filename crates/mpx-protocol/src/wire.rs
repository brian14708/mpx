use std::fmt;

use futures_util::Stream;
use http::response::Parts;
use serde_json::value::RawValue;

use crate::{
    ApiError, Codec, CodecContext, ModelResponse, Result, SseEvent, SseEvents,
    transcoder::{classify_context_overflow, error_header_details},
};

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

pub(crate) fn decode_error(codec: &dyn Codec, head: &Parts, raw: &RawValue) -> ApiError {
    let mut error = codec.decode_error(head, raw);
    classify_context_overflow(&mut error, Some(head.status));
    error_header_details(&mut error, head);
    error
}

pub(crate) fn decode_complete(
    codec: &dyn Codec,
    head: &Parts,
    raw: &RawValue,
    cx: &CodecContext,
) -> Result<ModelResponse> {
    let mut response = codec.decode_response(head, raw, cx)?;
    response.protocol.get_or_insert_with(|| codec.protocol());
    let has_tool_calls = crate::response::has_tool_calls(&response.content);
    let stop =
        crate::response::normalize_tool_stop_reason(response.stop_reason.clone(), has_tool_calls);
    response.stop_reason = stop;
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

    use crate::{
        ClientContext, ContentBlock, Error, EventStream, ModelRequest, ModelResponseBody, Protocol,
        Role, StreamEvent, ToolArguments, Transcoder, Usage, WireResponseBody,
    };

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
            block: ContentBlock::text("partial reply"),
        }]);
        let response = Transcoder::default()
            .buffer_stream(
                Response::new(ModelResponseBody::Stream(events)),
                &ClientContext::new(Protocol::ChatCompletions),
            )
            .await;
        assert!(matches!(response, Err(Error::Interrupted { .. })));
    }

    #[tokio::test]
    async fn parsed_json_replies_round_trip_semantically() {
        let transcoder = Transcoder::default();
        let protocol = Protocol::ChatCompletions;
        let client = ClientContext::new(protocol);
        let original = r#"{"id":"r", "model":"m","choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#;
        let decode = || {
            let raw = serde_json::value::RawValue::from_string(original.to_owned()).unwrap();
            transcoder
                .decode_reply(Response::new(WireResponseBody::Json(raw)), protocol)
                .unwrap()
        };
        let decoded = decode();
        let ModelResponseBody::Complete(expected) = decoded.body() else {
            panic!("expected a complete response")
        };
        let expected = expected.clone();
        let encoded = transcoder.encode_reply(decoded, &client).unwrap();
        let decoded = transcoder
            .decode_reply(encoded, protocol)
            .expect("encoded reply decodes");
        let ModelResponseBody::Complete(actual) = decoded.into_body() else {
            panic!("expected a complete reply")
        };
        assert_eq!(actual.content, expected.content);
        assert_eq!(actual.id, expected.id);
        assert_eq!(actual.model, expected.model);
        assert_eq!(actual.stop_reason, expected.stop_reason);
        assert_eq!(actual.usage.input_tokens, expected.usage.input_tokens);
        assert_eq!(actual.usage.output_tokens, expected.usage.output_tokens);
    }

    #[test]
    fn normalized_json_omits_defaults_and_keeps_explicit_values() {
        let request = ModelRequest::builder()
            .model("m")
            .messages(vec![crate::Message::text(Role::User, "hi")])
            .build();
        let value = serde_json::to_value(&request).unwrap();
        assert_eq!(
            value,
            json!({
                "model":"m","messages":[{"role":{"value":"user","text":"user"},"content":[{"type":"text","text":"hi"}]}]
            })
        );
        assert_eq!(
            serde_json::from_value::<ModelRequest>(value).unwrap(),
            request
        );
        assert_eq!(
            serde_json::to_value(Usage::builder().cached_input_tokens(0).build()).unwrap(),
            json!({"cached_input_tokens":0})
        );
        let mut request = request;
        request.parallel_tool_calls = Some(false);
        request.sampling.temperature = Some(0.0);
        let value = serde_json::to_value(&request).unwrap();
        assert_eq!(value["parallel_tool_calls"], json!(false));
        assert_eq!(value["sampling"], json!({"temperature":0.0}));

        let json_arguments = r#"{ "city": "Zürich" }"#;
        let args = ToolArguments::json(json_arguments);
        assert_eq!(serde_json::to_value(&args).unwrap(), json!(json_arguments));
        assert_eq!(
            serde_json::from_value::<ToolArguments>(json!(json_arguments)).unwrap(),
            args
        );
        assert_eq!(
            serde_json::to_value(ToolArguments::text("plain input")).unwrap(),
            json!({"text":"plain input"})
        );
    }
}
