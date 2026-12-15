use hashlink::LinkedHashSet;
use mpx_model::Diagnostic;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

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
    use mpx_model::{DiagnosticKind, DiagnosticStage, Protocol};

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
        let mut second = first.clone();
        second.path = "stream.extra".to_owned();
        let mut third = first.clone();
        third.message = "message metadata was omitted".to_owned();
        for warning in [&first, &second, &first, &third, &second] {
            log.clone().push(warning.clone());
        }
        assert_eq!(log.len(), 3);
        assert_eq!(log.emissions(), 5);
        assert_eq!(log.entries(), [first, second, third]);
    }
}
