# MPX Codec

A codec decodes a provider's JSON and server-sent events into Rust values
and encodes those values back into the provider's format. Each
[`Protocol`](mpx_model::Protocol) selects one built-in codec. The
[`Transcoder`] coordinates the source and destination codecs.

The shared [`ModelRequest`](mpx_model::ModelRequest),
[`ModelResponse`](mpx_model::ModelResponse), and [`StreamEvent`](mpx_model::StreamEvent)
live in `mpx-model`. The caller handles network I/O, byte limits during
collection, and SSE framing. `mpx-tower` provides these pieces for a gateway.

## Translate a request

```rust
use mpx_codec::Transcoder;
use mpx_model::Protocol;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let transcoder = Transcoder::default();
    let incoming = http::Request::post("/v1/chat/completions")
        .body(r#"{"model":"client-model","messages":[{"role":"user","content":"Hello"}]}"#)?;
    let mut request = transcoder.decode_json_request(incoming)?;
    assert_eq!(request.body().protocol, Some(Protocol::ChatCompletions));

    request.body_mut().model = "target-model".into();
    let attempt = transcoder.encode_request(&request, Protocol::Messages)?;
    assert_eq!(attempt.wire.uri().path(), "/v1/messages");
    let client = attempt.reply.client_context();
    assert_eq!(client.endpoint().protocol(), Protocol::ChatCompletions);
    Ok(())
}
```

Use [`PreparedRequest::reply`] for the same attempt's response. It remembers
the client format, streaming preferences, tool aliases, and diagnostics.
A request you build directly from `mpx-model` can go straight to
[`Transcoder::encode_request`].

[`Endpoint`] records the selected operation and its parameters. For example,
token counts always return a buffered count or an API error. A
[`ResponseLimits`] value gives the transport the limits for this attempt.
Translation failures use [`Error`]. A provider's error reply is a
[`ModelResponseBody::Error`] that middleware can inspect.

For a custom URL, set a [`RouteMatcher`] through [`Transcoder::builder`].
An explicit [`Endpoint`] request extension takes precedence over configured
routes, then MPX tries its built-in paths. Adding a new API family requires a
[`Protocol`](mpx_model::Protocol) variant and a corresponding codec.

For prompt-cache retries, use [`Transcoder::encode_request_for_upstream`]
with an [`UpstreamScope`] that identifies the account. A field rejection
can then inform future attempts on the same protocol, upstream, account,
and model. The caller controls whether to retry.

## Translation policy

When routing to a different model, set `ModelCapabilities::max_output_tokens`
to the known destination ceiling. Under `LossPolicy::Warn`, the encoder caps
an excessive explicit budget and reports the reduction. `LossPolicy::Reject`
returns an error. Equivalent models preserve the caller's output budget. The
separate `default_max_output_tokens` applies when a wire format needs a
budget and the caller omitted it.

When the destination advertises reasoning efforts, MPX uses its supported
levels and spellings even for the same model and protocol. A spelling change
is lossless. Selecting a different level or dropping an effort that has no
compatible level follows the loss policy. Without an advertised list, native
requests keep their original effort labels.

Both policies require schema enforcement for callable `strict: true`
functions. Gemini codecs use validated selection when representable and
reject incompatible mixes. A tool excluded by the choice or allowlist
does not impose a validation requirement.
