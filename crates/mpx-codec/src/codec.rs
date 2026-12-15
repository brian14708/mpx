use std::sync::Arc;

use http::StatusCode;
use serde_json::value::RawValue;

use crate::{
    ClientContext, Diagnostics, Endpoint, Error, LossPolicy, Result, StreamDecoder, StreamEncoder,
    transcoder::Options,
};
use mpx_model::{
    ApiError, Diagnostic, DiagnosticKind, DiagnosticSeverity, DiagnosticStage, ModelRequest,
    ModelResponse, Protocol,
    capability::{ModelCapabilities, ModelMatch},
};

/// Each API family has one stateless codec. Only stream encoders and decoders
/// need per-stream state.
pub(crate) const fn for_protocol(protocol: Protocol) -> &'static dyn Codec {
    match protocol {
        Protocol::ChatCompletions => &crate::openai_chat::ChatCompletionsCodec,
        Protocol::Responses => &crate::openai_responses::ResponsesCodec,
        Protocol::Messages => &crate::anthropic_messages::MessagesCodec,
        Protocol::GenerateContent => &crate::gemini::GenerateContentCodec,
        Protocol::Interactions => &crate::interactions::InteractionsCodec,
    }
}

/// Translates one API family's JSON and SSE to and from the shared model.
pub(crate) trait Codec: Send + Sync {
    /// Decodes a complete JSON request body for the detected endpoint.
    fn decode_request(
        &self,
        endpoint: &Endpoint,
        body: &RawValue,
        cx: &CodecContext,
    ) -> Result<ModelRequest>;

    /// Encodes a prepared request for the selected upstream endpoint.
    fn encode_request(
        &self,
        endpoint: &Endpoint,
        req: &ModelRequest,
        cx: &CodecContext,
    ) -> Result<http::Request<Box<RawValue>>>;

    /// Decodes a complete JSON success response.
    fn decode_response(&self, body: &RawValue, cx: &CodecContext) -> Result<ModelResponse>;

    /// Decodes a non-success body without discarding its provider error data.
    fn decode_error(&self, status: StatusCode, body: &RawValue) -> ApiError;

    /// Encodes a complete success response for the original client.
    fn encode_response(
        &self,
        response: &ModelResponse,
        client: &ClientContext,
        cx: &CodecContext,
    ) -> Result<Box<RawValue>>;

    /// Encodes an error in this protocol's wire shape.
    fn encode_error(&self, error: &ApiError) -> Box<RawValue>;

    /// Creates a stateful decoder for upstream SSE frames.
    fn stream_decoder(&self) -> Box<dyn StreamDecoder>;

    /// Creates a stateful encoder for the original client's SSE stream.
    fn stream_encoder(&self, client: &ClientContext) -> Box<dyn StreamEncoder>;
}

/// Mutable state for one sans-IO encode or decode operation.
#[derive(Debug, Clone)]
pub(crate) struct CodecContext {
    /// Shared immutable codec configuration.
    pub(crate) options: Arc<Options>,
    /// Invocation-local shared diagnostics.
    pub(crate) diagnostics: Diagnostics,
    stage: DiagnosticStage,
    source_protocol: Option<Protocol>,
    model_capabilities: Option<ModelCapabilities>,
    pub(crate) preserve_cache_parts: bool,
    pub(crate) tool_aliases: Option<Arc<crate::openai_responses::ToolAliases>>,
}

impl Default for CodecContext {
    fn default() -> Self {
        Self::new(Arc::new(Options::default()), Diagnostics::new())
    }
}

impl CodecContext {
    /// Creates a context from configuration and a shared diagnostics handle.
    #[must_use]
    pub(crate) const fn new(options: Arc<Options>, diagnostics: Diagnostics) -> Self {
        Self {
            options,
            diagnostics,
            stage: DiagnosticStage::ClientRequestDecode,
            source_protocol: None,
            model_capabilities: None,
            preserve_cache_parts: false,
            tool_aliases: None,
        }
    }

    /// Associates diagnostics from this operation with a transformation stage.
    #[must_use]
    pub(crate) const fn with_stage(mut self, stage: DiagnosticStage) -> Self {
        self.stage = stage;
        self
    }

    /// Supplies the resolved destination profile for outbound encoding.
    #[must_use]
    pub(crate) fn with_model_capabilities(mut self, profile: ModelCapabilities) -> Self {
        self.model_capabilities = Some(profile);
        self
    }

    /// Resolves model identity once for this outbound encoding operation.
    #[must_use]
    pub(crate) fn with_request_route(
        mut self,
        client: Option<&ClientContext>,
        request: &ModelRequest,
        protocol: Protocol,
        profile: Option<&ModelCapabilities>,
    ) -> Self {
        // Stored requests can still identify their origin without HTTP extensions.
        self.source_protocol = client
            .map(|client| client.endpoint().protocol())
            .or(request.protocol);
        if let Some(profile) = profile.filter(|profile| profile.protocol() == protocol) {
            return self.with_model_capabilities(profile.clone());
        }
        // Only an unrouted replay may infer identity from the wire ID. A
        // supplied profile can explicitly leave identity unresolved.
        let mut profile = ModelCapabilities::for_protocol(protocol);
        if let Some(client) = client
            && self.source_protocol == Some(protocol)
            && !client.request_model().trim().is_empty()
            && client.request_model() == request.model
        {
            profile.model_match = ModelMatch::Equivalent;
        }
        self.with_model_capabilities(profile)
    }

    /// Returns the destination profile, falling back to protocol-level defaults.
    #[must_use]
    pub(crate) fn model_capabilities(&self, protocol: Protocol) -> ModelCapabilities {
        self.model_capabilities
            .as_ref()
            .filter(|profile| profile.protocol() == protocol)
            .cloned()
            .unwrap_or_else(|| ModelCapabilities::for_protocol(protocol))
    }

    /// The original wire protocol, if this operation encodes a decoded request.
    #[must_use]
    pub(crate) const fn source_protocol(&self) -> Option<Protocol> {
        self.source_protocol
    }

    /// Whether the same model can receive a request control in its original wire form.
    #[must_use]
    pub(crate) fn preserves_native(&self, target: Protocol) -> bool {
        self.preserves_dialect(target, |protocol| protocol)
    }

    /// Checks a feature's wire representation independently of other features.
    ///
    /// Supply a key for each protocol that uses the same representation. Matching
    /// keys permit replay only for equivalent models. Opaque provider state still
    /// requires its own origin checks.
    #[must_use]
    pub(crate) fn preserves_dialect<D: Eq>(
        &self,
        target: Protocol,
        dialect: impl Fn(Protocol) -> D,
    ) -> bool {
        self.model_capabilities(target).preserves_controls() && self.shares_dialect(target, dialect)
    }

    pub(crate) fn shares_dialect<D: Eq>(
        &self,
        target: Protocol,
        dialect: impl Fn(Protocol) -> D,
    ) -> bool {
        self.source_protocol
            .is_some_and(|source| dialect(source) == dialect(target))
    }

    /// Records a loss, returning an error when [`LossPolicy::Reject`] is active.
    pub(crate) fn diagnose(
        &self,
        kind: DiagnosticKind,
        protocol: Protocol,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Result<()> {
        self.diagnose_with_severity(DiagnosticSeverity::Warning, kind, protocol, path, message)
    }

    /// Records a translation detail at informational severity.
    pub(crate) fn note(
        &self,
        kind: DiagnosticKind,
        protocol: Protocol,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Result<()> {
        self.diagnose_with_severity(DiagnosticSeverity::Info, kind, protocol, path, message)
    }

    /// Records a translation change at the given severity. Strict loss policy
    /// rejects both informational and warning diagnostics.
    pub(crate) fn diagnose_with_severity(
        &self,
        severity: DiagnosticSeverity,
        kind: DiagnosticKind,
        protocol: Protocol,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Result<()> {
        let diagnostic = self.diagnostic(severity, kind, protocol, path.into(), message.into());
        let error = (self.options.loss_policy == LossPolicy::Reject).then(|| Error::LossPolicy {
            message: format!("{}: {}", diagnostic.path, diagnostic.message),
        });
        self.diagnostics.push(diagnostic);
        error.map_or(Ok(()), Err)
    }

    /// Records a lossless normalization without applying [`LossPolicy`].
    pub(crate) fn report_lossless(
        &self,
        kind: DiagnosticKind,
        protocol: Protocol,
        path: impl Into<String>,
        message: impl Into<String>,
    ) {
        self.diagnostics.push(self.diagnostic(
            DiagnosticSeverity::Info,
            kind,
            protocol,
            path.into(),
            message.into(),
        ));
    }

    fn diagnostic(
        &self,
        severity: DiagnosticSeverity,
        kind: DiagnosticKind,
        protocol: Protocol,
        path: String,
        message: String,
    ) -> Diagnostic {
        Diagnostic::builder()
            .stage(self.stage)
            .severity(severity)
            .kind(kind)
            .protocol(protocol)
            .path(path)
            .message(message)
            .build()
    }
}

#[cfg(test)]
mod capability_tests {
    use super::*;
    #[test]
    fn model_capabilities_apply_only_to_their_protocol() {
        let mut profile = ModelCapabilities::for_protocol(Protocol::Messages);
        profile.sampling = false;
        profile.default_max_output_tokens = 4096;
        let cx = CodecContext::default().with_model_capabilities(profile.clone());
        assert_eq!(cx.model_capabilities(Protocol::Messages), profile);
        assert_eq!(
            cx.model_capabilities(Protocol::Responses),
            ModelCapabilities::for_protocol(Protocol::Responses),
        );
    }
}
