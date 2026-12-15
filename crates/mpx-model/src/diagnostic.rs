use crate::Protocol;
use bon::Builder;
use serde::{Deserialize, Serialize};

/// The kind of change made while translating between protocols.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticKind {
    /// Data could not be represented and was omitted.
    Dropped,
    /// Data was retained with changed or approximate semantics.
    Approximated,
    /// Data required by the target was deterministically synthesized.
    Synthesized,
    /// A less expressive fallback representation was used.
    Fallback,
}

/// The protocol transformation that produced a diagnostic.
///
/// Keeping the stage separate from [`Diagnostic::protocol`] makes the role of
/// the protocol unambiguous. Decode stages name the source wire protocol;
/// encode stages name the target wire protocol.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticStage {
    /// Client wire data was decoded into the normalized request model.
    ClientRequestDecode,
    /// The normalized request was encoded for an upstream provider.
    UpstreamRequestEncode,
    /// Upstream provider data was decoded into the normalized response model.
    UpstreamResponseDecode,
    /// The normalized response was encoded for the original client.
    ClientResponseEncode,
}

impl DiagnosticStage {
    /// Stable label used in diagnostics and trace output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClientRequestDecode => "client_request_decode",
            Self::UpstreamRequestEncode => "upstream_request_encode",
            Self::UpstreamResponseDecode => "upstream_response_decode",
            Self::ClientResponseEncode => "client_response_encode",
        }
    }
}

/// How prominently a translation diagnostic should be presented.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    /// A wire-format change or the loss of ancillary detail.
    Info,
    /// A translation change that may affect behavior or correctness.
    #[default]
    Warning,
}

impl DiagnosticSeverity {
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde invokes this as a function pointer taking `&Self`"
    )]
    const fn is_warning(&self) -> bool {
        matches!(self, Self::Warning)
    }
}

/// One observable translation diagnostic.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Builder, Serialize, Deserialize)]
pub struct Diagnostic {
    /// Transformation stage that produced this diagnostic.
    pub stage: DiagnosticStage,
    /// Presentation severity, independent of the loss policy.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "DiagnosticSeverity::is_warning")]
    pub severity: DiagnosticSeverity,
    /// Kind of translation change.
    pub kind: DiagnosticKind,
    /// Source protocol for decode stages and target protocol for encode stages.
    pub protocol: Protocol,
    /// JSON-style path to the affected value.
    #[builder(into)]
    pub path: String,
    /// Explanation of the change.
    #[builder(into)]
    pub message: String,
}
