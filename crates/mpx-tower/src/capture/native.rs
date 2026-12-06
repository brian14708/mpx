use std::time::Instant;

use bytes::Bytes;
use http::{HeaderMap, Method, Request, Response, Uri, request::Parts};
use mpx_graph::CallOutcome;
use mpx_protocol::{
    ApiErrorKind, DecodedResponse, Endpoint, ModelRequest, Operation, Protocol,
    ResponseAccumulator, ResponseDecoder, StreamEvent, Translator,
};
use mpx_store::{Bundle, HttpHeader, RawBody, StreamEnd};

use super::{CaptureLimits, Reservation, StreamMetadata, outcome_from_accumulator};
use crate::ingress::decode_content_encoding;

#[derive(Debug)]
pub(super) struct NativeRequest {
    translator: Translator,
    method: Method,
    uri: Uri,
    protocol: Protocol,
}

#[derive(Debug)]
pub(super) struct RequestDecodeError {
    pub(super) reason: &'static str,
    pub(super) session: Option<String>,
}

impl NativeRequest {
    pub(super) fn new(parts: &Parts, translator: Translator, protocol: Protocol) -> Self {
        Self {
            translator,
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
            &self.translator,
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
        self.translator
            .detect(head)
            .ok()
            .filter(|endpoint| !endpoint.is_native())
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
        let protocol = endpoint.as_ref().map_or(self.protocol, Endpoint::protocol);
        let header_session = || {
            self.translator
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
            self.translator
                .session_id_from_wire_hint(protocol, headers, &body)
        };
        let Some(endpoint) =
            endpoint.filter(|endpoint| matches!(endpoint.operation(), Operation::Generate))
        else {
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
        self.translator
            .decode_request(Request::from_parts(head, body.clone()))
            .map(Request::into_body)
            .map_err(|_| RequestDecodeError {
                reason: "request_decode",
                session: session_hint().ok().flatten(),
            })
    }

    pub(super) fn model_from_endpoint(&self, headers: &HeaderMap) -> Option<String> {
        self.detect_endpoint(&self.head(headers))
            .and_then(|endpoint| endpoint.model_from_path().map(str::to_owned))
    }
}

/// A captured response outcome and the reservation holding it, or the reason it was omitted.
pub(super) type CapturedResponse = Result<(CallOutcome, Reservation), &'static str>;

/// Decode native bytes once, retaining only the first error and the events observed so far.
#[derive(Debug)]
pub(super) struct NativeDecoding {
    decoder: ResponseDecoder,
    failure: Option<mpx_protocol::Error>,
    transcript: Result<ResponseAccumulator, &'static str>,
    allocation: Reservation,
}

impl NativeDecoding {
    pub(super) fn new(decoder: ResponseDecoder, allocation: Reservation) -> Self {
        Self {
            decoder,
            failure: None,
            transcript: Ok(ResponseAccumulator::new()),
            allocation,
        }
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
            Ok(DecodedResponse::Complete(response)) => CallOutcome::complete(response),
            Ok(DecodedResponse::Error(error)) => CallOutcome::Error { error },
            Err(mpx_protocol::Error::Interrupted { .. }) => {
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
    translator: &Translator,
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
    let decoder = translator
        .response_decoder(protocol, head.into_parts().0)
        .map_err(|_| "response_decode")?;
    let mut decoding = NativeDecoding::new(decoder, allocation);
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
    use mpx_store::{Event, HttpHeader, HttpMetadata, Outcome, RawBody, RequestLog};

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
                event: Event {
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
                &Translator::default(),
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
