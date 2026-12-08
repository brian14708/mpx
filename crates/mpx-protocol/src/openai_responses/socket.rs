/// Marks a request that arrived as a WebSocket turn.
#[derive(Debug, Clone, Copy)]
pub struct SocketTurn {
    /// Whether the turn is a `generate: false` warmup.
    warmup: bool,
}

impl SocketTurn {
    /// Marks a parsed request as a socket turn.
    #[must_use]
    pub const fn new(warmup: bool) -> Self {
        Self { warmup }
    }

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
            .get::<Self>()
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
}
