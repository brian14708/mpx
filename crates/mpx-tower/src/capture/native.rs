use crate::transport::{HttpTranscoder as _, ResponseBuffer, SseFramer, is_event_stream};
use std::time::Instant;

use bytes::Bytes;
use http::{HeaderMap, Method, Request, Response, Uri, request::Parts};
use mpx_graph::CallOutcome;
use mpx_protocol::{
    ApiError, ApiErrorKind, Endpoint, Error, ModelRequest, ModelResponse, ModelResponseBody,
    Protocol, ResponseAccumulator, ResponseStreamDecoder, StreamEvent, Transcoder,
    WireResponseBody,
};
use mpx_store::{Bundle, HttpHeader, RawBody, StreamEnd};

use super::{CaptureLimits, Reservation, StreamMetadata, outcome_from_accumulator};
use crate::ingress::decode_content_encoding;

#[derive(Debug)]
pub(super) struct NativeRequest {
    transcoder: Transcoder,
    method: Method,
    uri: Uri,
    protocol: Option<Protocol>,
}

#[derive(Debug)]
pub(super) struct RequestDecodeError {
    pub(super) reason: &'static str,
    pub(super) session: Option<String>,
}

impl NativeRequest {
    pub(super) fn new(parts: &Parts, transcoder: Transcoder, protocol: Option<Protocol>) -> Self {
        Self {
            transcoder,
            method: parts.method.clone(),
            uri: parts.uri.clone(),
            protocol,
        }
    }

    /// Use the live response observation when available. Compressed and unsuccessful responses
    /// are decoded from the raw capture.
    pub(super) fn response(
        &self,
        bundle: &Bundle,
        response: Option<CapturedResponse>,
        limits: &CaptureLimits,
    ) -> CapturedResponse {
        if let Some(response) = response {
            return response;
        }
        let protocol = bundle
            .attempts
            .last()
            .and_then(|attempt| attempt.event.protocol.as_deref()?.parse::<Protocol>().ok())
            .ok_or("unsupported_native_route")?;
        let body = bundle
            .request
            .raw
            .as_ref()
            .and_then(|raw| raw.response.as_ref());
        observe_response(
            bundle,
            body,
            protocol,
            &self.transcoder,
            limits.reservation(),
        )
    }

    /// Request head used only to detect the underlying model endpoint.
    fn head(&self, headers: &HeaderMap) -> Parts {
        let mut head = Request::new(());
        *head.method_mut() = self.method.clone();
        *head.uri_mut() = self.uri.clone();
        head.headers_mut().clone_from(headers);
        head.into_parts().0
    }

    fn detect_endpoint(&self, head: &Parts) -> Option<Endpoint> {
        self.transcoder
            .detect(head)
            .filter(|endpoint| !endpoint.is_passthrough())
    }

    pub(super) fn decode_request(
        &self,
        headers: &HeaderMap,
        bundle: &Bundle,
        limit: usize,
    ) -> Result<ModelRequest, RequestDecodeError> {
        // Detect the underlying model endpoint without the passthrough override.
        let mut head = self.head(headers);
        let endpoint = self.detect_endpoint(&head);
        let protocol = endpoint.as_ref().map(Endpoint::protocol).or(self.protocol);
        let header_session = || {
            self.transcoder
                .session_id_from_headers(protocol, headers)
                .ok()
                .flatten()
        };
        let raw = bundle
            .request
            .raw
            .as_ref()
            .and_then(|raw| raw.request.as_ref())
            .filter(|body| body.complete)
            .ok_or_else(|| RequestDecodeError {
                reason: "request_body_unavailable",
                session: header_session(),
            })?;
        let body = decode_content_encoding(
            &mut head.headers,
            Bytes::copy_from_slice(&raw.bytes),
            Some(limit),
        )
        .map_err(|_| RequestDecodeError {
            reason: "request_decode",
            session: header_session(),
        })?;
        let session_hint = || {
            let Some(protocol) = protocol else {
                return Ok(None);
            };
            let Ok(json) = serde_json::from_slice(&body) else {
                return Ok(None);
            };
            self.transcoder
                .session_id_from_wire(protocol, headers, json)
        };
        let Some(endpoint) = endpoint.filter(Endpoint::is_generation) else {
            let session = session_hint()
                .map(|hint| hint.or_else(header_session))
                .ok()
                .flatten();
            return Err(RequestDecodeError {
                reason: "unsupported_native_route",
                session,
            });
        };
        head.extensions.insert(endpoint);
        self.transcoder
            .decode_http_request(Request::from_parts(head, body.clone()))
            .map(Request::into_body)
            .or_else(|_| {
                if protocol == Some(Protocol::GenerateContent)
                    && let Some(request) = self.budget_capture(headers, &body)
                {
                    return Ok(request);
                }
                Err(RequestDecodeError {
                    reason: "request_decode",
                    session: session_hint().ok().flatten(),
                })
            })
    }

    // The Google agent still sends a numeric budget. Keep that evidence on the
    // captured request without changing wire forwarding or translation policy.
    fn budget_capture(&self, headers: &HeaderMap, body: &Bytes) -> Option<ModelRequest> {
        let mut json: serde_json::Value = serde_json::from_slice(body).ok()?;
        let thinking = json
            .pointer_mut("/generationConfig/thinkingConfig")?
            .as_object_mut()?;
        if thinking.contains_key("thinkingLevel") || thinking.contains_key("thinking_level") {
            return None;
        }
        let budget = thinking
            .remove("thinkingBudget")?
            .as_i64()
            .filter(|v| *v >= -1)?;
        let mut head = self.head(headers);
        let endpoint = self.detect_endpoint(&head)?;
        head.extensions.insert(endpoint);
        let bytes = Bytes::from(serde_json::to_vec(&json).ok()?);
        let mut request = self
            .transcoder
            .decode_http_request(Request::from_parts(head, bytes))
            .ok()?
            .into_body();
        request.extensions.insert_namespace(
            "mpx.capture",
            serde_json::Map::from_iter([("thinkingBudget".into(), budget.into())]),
        );
        Some(request)
    }

    pub(super) fn endpoint(&self, headers: &HeaderMap) -> Option<Endpoint> {
        self.detect_endpoint(&self.head(headers))
    }
}

/// A captured response outcome and the reservation holding it, or the reason it was omitted.
pub(super) type CapturedResponse = Result<(CallOutcome, Reservation), &'static str>;

#[derive(Debug)]
pub(super) enum DecodedResponse {
    Complete(Box<ModelResponse>),
    Error(ApiError),
    Stream,
    Incomplete,
}

/// Separates transport sniffing and framing from translation of captured provider payloads.
#[derive(Debug)]
struct NativeResponse {
    transcoder: Transcoder,
    protocol: Protocol,
    head: http::response::Parts,
    state: NativeResponseState,
}

#[derive(Debug)]
enum NativeResponseState {
    Buffered(ResponseBuffer),
    Stream(Box<(SseFramer, ResponseStreamDecoder)>),
    Terminal,
}

impl NativeResponse {
    fn new(
        transcoder: Transcoder,
        protocol: Protocol,
        head: http::response::Parts,
    ) -> mpx_protocol::Result<Self> {
        let state = if head.status.is_success() && is_event_stream(&head.headers) {
            Self::stream(&transcoder, protocol)?
        } else {
            NativeResponseState::Buffered(ResponseBuffer::new(head.status.is_success()))
        };
        Ok(Self {
            transcoder,
            protocol,
            head,
            state,
        })
    }

    fn stream(
        transcoder: &Transcoder,
        protocol: Protocol,
    ) -> mpx_protocol::Result<NativeResponseState> {
        let framing = SseFramer::new(transcoder.codec_options().max_sse_event_bytes);
        let decoder = transcoder.response_stream_decoder(protocol)?;
        Ok(NativeResponseState::Stream(Box::new((framing, decoder))))
    }

    const fn is_stream(&self) -> bool {
        matches!(
            self.state,
            NativeResponseState::Stream(_) | NativeResponseState::Terminal
        )
    }

    fn push(
        &mut self,
        mut bytes: Bytes,
        mut observe: impl FnMut(StreamEvent),
    ) -> mpx_protocol::Result<()> {
        if let NativeResponseState::Buffered(buffer) = &mut self.state {
            let Some(tail) =
                buffer.push(bytes, self.transcoder.codec_options().max_response_bytes)?
            else {
                return Ok(());
            };
            let prefix = std::mem::take(buffer).into_bytes();
            self.state = Self::stream(&self.transcoder, self.protocol)?;
            self.push_frames(prefix, &mut observe)?;
            bytes = tail;
        }
        self.push_frames(bytes, observe)
    }

    fn push_frames(
        &mut self,
        bytes: Bytes,
        mut observe: impl FnMut(StreamEvent),
    ) -> mpx_protocol::Result<()> {
        if let NativeResponseState::Stream(stream) = &mut self.state {
            let (framing, decoder) = stream.as_mut();
            if framing.push(bytes, |frame| {
                decoder
                    .push(frame, &mut observe)
                    .map(mpx_protocol::StreamStatus::is_terminal)
            })? {
                self.state = NativeResponseState::Terminal;
            }
        }
        Ok(())
    }

    fn finish(
        self,
        eof: bool,
        mut observe: impl FnMut(StreamEvent),
    ) -> mpx_protocol::Result<DecodedResponse> {
        match self.state {
            NativeResponseState::Terminal => Ok(DecodedResponse::Stream),
            NativeResponseState::Stream(stream) => {
                if eof {
                    let (framing, mut decoder) = *stream;
                    if !framing.finish(|frame| {
                        decoder
                            .push(frame, &mut observe)
                            .map(mpx_protocol::StreamStatus::is_terminal)
                    })? {
                        decoder.finish(observe)?;
                    }
                }
                Ok(DecodedResponse::Stream)
            }
            NativeResponseState::Buffered(_) if !eof => Ok(DecodedResponse::Incomplete),
            NativeResponseState::Buffered(buffer) => {
                let bytes = buffer.into_bytes();
                let raw = serde_json::from_slice(&bytes)
                    .or_else(|error| {
                        if self.head.status.is_success() {
                            Err(error)
                        } else {
                            serde_json::value::to_raw_value(&String::from_utf8_lossy(&bytes))
                        }
                    })
                    .map_err(|error| Error::Protocol {
                        protocol: self.protocol,
                        message: error.to_string(),
                    })?;
                let response = Response::from_parts(self.head, WireResponseBody::Json(raw));
                match self
                    .transcoder
                    .decode_reply(response, self.protocol)?
                    .into_body()
                {
                    ModelResponseBody::Complete(response) => {
                        Ok(DecodedResponse::Complete(Box::new(response)))
                    }
                    ModelResponseBody::Error(error) => Ok(DecodedResponse::Error(error)),
                    _ => Err(Error::Internal {
                        message: "expected a buffered generation response".to_owned(),
                    }),
                }
            }
        }
    }
}

/// Decode native bytes once, retaining only the first error and the events observed so far.
#[derive(Debug)]
pub(super) struct NativeDecoding {
    decoder: NativeResponse,
    failure: Option<Error>,
    transcript: Result<ResponseAccumulator, &'static str>,
    allocation: Reservation,
}

impl NativeDecoding {
    pub(super) fn new(
        transcoder: Transcoder,
        protocol: Protocol,
        head: http::response::Parts,
        allocation: Reservation,
    ) -> mpx_protocol::Result<Self> {
        Ok(Self {
            decoder: NativeResponse::new(transcoder, protocol, head)?,
            failure: None,
            transcript: Ok(ResponseAccumulator::new()),
            allocation,
        })
    }

    pub(super) const fn is_stream(&self) -> bool {
        self.decoder.is_stream()
    }

    fn observe(
        transcript: &mut Result<ResponseAccumulator, &'static str>,
        allocation: &mut Reservation,
        event: StreamEvent,
    ) {
        if let Ok(accumulator) = transcript {
            match allocation.grow_for(&event) {
                Ok(()) => accumulator.push(event),
                Err(reason) => *transcript = Err(reason),
            }
        }
    }

    pub(super) fn push(&mut self, bytes: Bytes, mut observe: impl FnMut(&StreamEvent)) -> bool {
        if self.failure.is_some() {
            return false;
        }
        let was_streaming = self.decoder.is_stream();
        self.failure = self
            .decoder
            .push(bytes, |event| {
                observe(&event);
                Self::observe(&mut self.transcript, &mut self.allocation, event);
            })
            .err();
        !was_streaming && self.decoder.is_stream()
    }

    pub(super) fn finish(
        self,
        complete: bool,
        upstream_eof: bool,
        metadata: Option<(&mut StreamMetadata, Instant)>,
    ) -> CapturedResponse {
        let Self {
            decoder,
            failure,
            mut transcript,
            mut allocation,
        } = self;
        let streaming = decoder.is_stream();
        // Only streams can be flushed after an early upstream EOF.
        let eof = complete || (upstream_eof && streaming);
        let mut metadata = metadata.filter(|_| complete);
        let result = failure.map_or_else(
            || {
                decoder.finish(eof, |event| {
                    if let Some((metadata, started)) = &mut metadata {
                        metadata.observe(&event, *started);
                    }
                    Self::observe(&mut transcript, &mut allocation, event);
                })
            },
            Err,
        );
        if let Some((metadata, _)) = metadata {
            metadata.finish_native(&result);
        }
        let accumulator = transcript?;
        let outcome = match result {
            Ok(DecodedResponse::Complete(response)) => CallOutcome::complete(*response),
            Ok(DecodedResponse::Error(error)) => CallOutcome::Error { error },
            Err(Error::Interrupted { .. }) => {
                outcome_from_accumulator(accumulator, Some(ApiErrorKind::Interrupted))
            }
            Err(_) if complete && streaming => {
                outcome_from_accumulator(accumulator, Some(ApiErrorKind::BadResponse))
            }
            Err(error) if complete => CallOutcome::interrupted(Some(error.to_api_error())),
            Ok(DecodedResponse::Stream | DecodedResponse::Incomplete) | Err(_) => {
                outcome_from_accumulator(accumulator, None)
            }
        };
        Ok((outcome, allocation))
    }
}

/// Decode a response from its raw capture, for responses not decoded while they streamed.
fn observe_response(
    bundle: &Bundle,
    body: Option<&RawBody>,
    protocol: Protocol,
    transcoder: &Transcoder,
    allocation: Reservation,
) -> CapturedResponse {
    let http = &bundle.request.event.http;
    let (Some(status), Some(body)) = (http.status, body) else {
        return Ok((CallOutcome::interrupted(None), allocation));
    };
    let mut response = Response::builder().status(status);
    if let Some(headers) = response.headers_mut() {
        for HttpHeader { name, value } in http.response_headers.iter().flatten() {
            if let (Ok(name), Ok(value)) = (
                name.parse::<http::HeaderName>(),
                value.parse::<http::HeaderValue>(),
            ) {
                headers.append(name, value);
            }
        }
    }
    let mut head = response.body(()).map_err(|_| "response_decode")?;
    let bytes = match decode_content_encoding(
        head.headers_mut(),
        Bytes::copy_from_slice(&body.bytes),
        Some(allocation.remaining()),
    ) {
        Ok(bytes) => bytes,
        Err(_) if !body.complete => {
            return Ok((CallOutcome::interrupted(None), allocation));
        }
        Err(_) => return Err("response_decode"),
    };
    let mut decoding = NativeDecoding::new(
        transcoder.clone(),
        protocol,
        head.into_parts().0,
        allocation,
    )
    .map_err(|_| "response_decode")?;
    decoding.push(bytes, |_| {});
    decoding.finish(
        body.complete,
        bundle.request.event.stream_end == Some(StreamEnd::UpstreamTruncated),
        None,
    )
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use flate2::{Compression, write::GzEncoder};
    use mpx_store::{HttpHeader, HttpMetadata, Outcome, RawBody, RequestCompletion, RequestLog};

    use super::*;
    use crate::capture::CaptureLimits;

    #[test]
    fn incomplete_compressed_response_preserves_interrupted_call() {
        let mut gzip = GzEncoder::new(Vec::new(), Compression::default());
        gzip.write_all(br#"{"id":"message","type":"message","role":"assistant"}"#)
            .unwrap();
        let mut compressed = gzip.finish().unwrap();
        compressed.truncate(compressed.len() - 8);
        let mut limits = CaptureLimits::default();
        limits.in_flight = limits.per_transcript;
        let bundle = Bundle {
            request: RequestLog {
                owner: "owner".into(),
                request_id: "request".into(),
                conversation: None,
                call_kind: None,
                event: RequestCompletion {
                    started_at: 0,
                    observed_at: 1,
                    duration_ns: 1,
                    time_to_first_token_ns: None,
                    time_per_output_token_ns: None,
                    protocol: Some("messages".into()),
                    operation: Some("generate".into()),
                    provider: None,
                    model: Some("model".into()),
                    response_model: None,
                    service_tier: None,
                    http: HttpMetadata {
                        status: Some(200),
                        response_headers: Some(vec![HttpHeader {
                            name: "content-encoding".into(),
                            value: "gzip".into(),
                        }]),
                        ..HttpMetadata::default()
                    },
                    outcome: Outcome::Interrupted,
                    error: None,
                    streaming: true,
                    stream_end: Some(StreamEnd::ClientCancelled),
                    usage: mpx_protocol::Usage::default(),
                    cost: None,
                    trace: None,
                    attributes: std::collections::BTreeMap::new(),
                    extensions: mpx_protocol::Extensions::new(),
                    source: None,
                },
                diagnostics: Vec::new(),
                transcript_omission: None,
                raw: None,
                raw_omission: None,
            },
            attempts: Vec::new(),
            call: None,
        };
        let body = RawBody {
            bytes: compressed,
            complete: false,
        };
        assert!(matches!(
            observe_response(
                &bundle,
                Some(&body),
                Protocol::Messages,
                &Transcoder::default(),
                limits.reservation(),
            ),
            Ok((
                CallOutcome::Interrupted {
                    partial: None,
                    error: None,
                },
                _
            ))
        ));
    }
}
