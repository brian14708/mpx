use bon::Builder;
use serde::{Deserialize, Serialize};

/// Per-call timing, latency, retry, and cost metadata supplied by `mpx-store`
/// or via [`crate::Fact::Metrics`].
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct CallMetrics {
    /// Request start timestamp in Unix nanoseconds.
    pub started_at_ns: Option<u64>,
    /// Request completion/observation timestamp in Unix nanoseconds.
    pub observed_at_ns: Option<u64>,
    /// Total inference wall time in nanoseconds.
    pub duration_ns: Option<u64>,
    /// Time to first token in nanoseconds, when streaming.
    pub time_to_first_token_ns: Option<u64>,
    /// Provider name (e.g. `"anthropic"`, `"openai"`, `"google"`).
    #[builder(into)]
    pub provider: Option<String>,
    /// Cost in USD (when complete pricing was available).
    pub cost_usd: Option<f64>,
    /// Cost provenance (`"reported"` or `"estimated"`).
    #[builder(into)]
    pub cost_source: Option<String>,
    /// Number of low-level transport retries (upstream attempts minus 1).
    pub retry_count: Option<u64>,
    /// Originating gateway request identifier.
    #[builder(into)]
    pub request_id: Option<String>,
}

impl CallMetrics {
    /// Apply supplied measurements, keeping existing fields when an update omits them.
    pub(crate) fn merge(&mut self, incoming: &Self) {
        self.started_at_ns = incoming.started_at_ns.or(self.started_at_ns);
        self.observed_at_ns = incoming.observed_at_ns.or(self.observed_at_ns);
        self.duration_ns = incoming.duration_ns.or(self.duration_ns);
        self.time_to_first_token_ns = incoming
            .time_to_first_token_ns
            .or(self.time_to_first_token_ns);
        self.cost_usd = incoming.cost_usd.or(self.cost_usd);
        self.retry_count = incoming.retry_count.or(self.retry_count);
        if incoming.provider.is_some() {
            self.provider.clone_from(&incoming.provider);
        }
        if incoming.cost_source.is_some() {
            self.cost_source.clone_from(&incoming.cost_source);
        }
        if incoming.request_id.is_some() {
            self.request_id.clone_from(&incoming.request_id);
        }
    }
}
