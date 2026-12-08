use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bon::Builder;
use hashlink::LinkedHashSet;
use serde::{Deserialize, Serialize};

use crate::Protocol;

/// How strictly a translation treats information loss.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LossPolicy {
    /// Record loss and continue with the closest valid representation.
    #[default]
    Warn,
    /// Turn every loss diagnostic into a translation error.
    Reject,
}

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
    #[allow(clippy::trivially_copy_pass_by_ref)] // Serde passes the field by reference.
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

/// A cheap, shared handle that keeps each distinct diagnostic once.
///
/// A handle is placed in request and response extensions. Stream segments and
/// continuation layers clone it so diagnostics remain in one invocation log.
#[derive(Debug, Clone, Default)]
pub struct Diagnostics {
    log: Arc<Mutex<DiagnosticLog>>,
}

#[derive(Debug, Default)]
struct DiagnosticLog {
    entries: LinkedHashSet<Diagnostic>,
    emissions: usize,
}

impl Diagnostics {
    /// Creates an empty diagnostics log.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a diagnostic if it has not already appeared in this log.
    pub fn push(&self, diagnostic: Diagnostic) {
        let mut log = self.lock();
        log.emissions += 1;
        // Replacing an existing entry preserves its original position.
        let _ = log.entries.replace(diagnostic);
    }

    /// Returns each distinct diagnostic in first-seen order.
    #[must_use]
    pub fn entries(&self) -> Vec<Diagnostic> {
        self.lock().entries.iter().cloned().collect()
    }

    /// Returns whether no diagnostics have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock().entries.is_empty()
    }

    /// Returns the number of distinct diagnostics.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().entries.len()
    }

    /// Counts repeated diagnostics so an earlier repair cannot hide a new one.
    pub(crate) fn emissions(&self) -> usize {
        self.lock().emissions
    }

    fn lock(&self) -> MutexGuard<'_, DiagnosticLog> {
        self.log.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_log_keeps_distinct_warnings_in_first_seen_order() {
        let log = Diagnostics::new();
        let first = Diagnostic::builder()
            .stage(DiagnosticStage::UpstreamResponseDecode)
            .kind(DiagnosticKind::Dropped)
            .protocol(Protocol::GenerateContent)
            .path("stream.content.extra")
            .message("response metadata was omitted")
            .build();
        let second = Diagnostic {
            path: "stream.extra".to_owned(),
            ..first.clone()
        };
        let third = Diagnostic {
            message: "message metadata was omitted".to_owned(),
            ..first.clone()
        };
        for warning in [&first, &second, &first, &third, &second] {
            log.clone().push(warning.clone());
        }
        assert_eq!(log.len(), 3);
        assert_eq!(log.emissions(), 5);
        assert_eq!(log.entries(), [first, second, third]);
    }

    #[test]
    fn diagnostic_stage_round_trips() {
        let staged: Diagnostic = serde_json::from_value(serde_json::json!({
            "stage": "client_request_decode",
            "kind": "approximated",
            "protocol": "messages",
            "path": "messages[0].role",
            "message": "role changed"
        }))
        .unwrap();
        assert_eq!(staged.stage, DiagnosticStage::ClientRequestDecode);
        assert_eq!(
            serde_json::to_value(&staged).unwrap()["stage"],
            "client_request_decode"
        );

        let missing_stage = serde_json::from_value::<Diagnostic>(serde_json::json!({
            "kind": "dropped",
            "protocol": "responses",
            "path": "response.logprobs",
            "message": "scores omitted"
        }));
        assert!(missing_stage.is_err());
    }
}
