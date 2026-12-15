# MPX Model

Use `mpx-model` to build conversations, validate a request, inspect usage,
or collect a stream of [`StreamEvent`] values with [`ResponseAccumulator`].
[`ModelRequest`] and [`ModelResponse`] are ordinary Rust values. They work
in offline tools without an HTTP client or an async runtime.

[`Protocol`] identifies an API family, such as [`Protocol::Messages`].
A decoded request remembers that origin so a translator can interpret
provider-specific fields. The destination is chosen separately when
encoding with `mpx-codec`. Use `mpx-tower` to handle HTTP and retries.

```rust
use mpx_model::{Message, ModelRequest};

let mut request = ModelRequest::new("model", [Message::user("What is 6 × 7?")]);
request.messages.push(Message::assistant("42"));
assert_eq!(request.messages.len(), 2);
```

## Continue a stored response

For APIs that keep history on the server, set
[`ModelRequest::previous_response_id`] to the final [`ModelResponse::id`].
The same [`ResponseId`] type travels through stream events and serializes
as a string. The host must authorize reuse on the original upstream account.

```rust
use mpx_model::{Message, ModelRequest, ModelResponse, Protocol};

let prior = ModelResponse::builder().id("resp_1").build();
let followup = ModelRequest::builder()
    .protocol(Protocol::Responses)
    .model("model")
    .previous_response_id(prior.id)
    .messages([Message::user("Give me another example.")])
    .build();
assert_eq!(followup.previous_response_id.unwrap(), "resp_1");
```

The provider's `store` setting applies to the new response. It lives in
[`ModelRequest::extensions`] independently of the previous response ID.

## Model validation

[`capability::RouteCapabilities::validate`] checks a request against a route
and reports the first [`capability::UnsupportedFeature`]. A provider's
[`ApiError`] is response data. [`StreamError`] describes a failure while
assembling a response from events.

The enums matched by provider codecs, including `Protocol`, `Block`,
`BlockDelta`, and `StreamEvent`, are exhaustive. Adding a variant prompts
the compiler to flag translations that need updating. Use `EnumToken` to
retain unfamiliar provider spellings and `Block::Native` for unmodeled content.
