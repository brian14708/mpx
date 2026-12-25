//! Strongly typed ATIF v2.0 NDJSON wire types and in-memory document models.

use std::{collections::BTreeMap, num::NonZeroU32};

use bon::Builder;
pub use mpx_model::Citation;
use mpx_model::{BlobReference, Extensions};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::{As, DisplayFromStr, PickFirst, Same};

// Accept protojson decimal strings on input, but always emit JSON integers.
type OptionalInteger = As<Option<PickFirst<(Same, DisplayFromStr)>>>;
type IntegerList = As<Vec<PickFirst<(Same, DisplayFromStr)>>>;

/// Structured error payload for steps, actions, or trajectories.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ErrorInfo {
    /// Machine-readable error code.
    #[builder(into)]
    pub code: Option<String>,
    /// Human-readable error message.
    #[builder(into)]
    pub message: Option<String>,
    /// Namespaced provider or runtime error details.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Strategy used when producing an inline preview of a truncated field.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncationStrategy {
    /// Preserved the leading bytes/characters.
    Head,
    /// Preserved the trailing bytes/characters.
    Tail,
    /// Preserved both leading and trailing excerpts.
    HeadTail,
}

/// Metadata describing an inline-truncated field and its optional full blob.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct TruncationInfo {
    /// Original un-truncated UTF-8 or serialized JSON byte length.
    #[serde(default, with = "OptionalInteger")]
    pub original_bytes: Option<u64>,
    /// Preview extraction strategy.
    pub strategy: Option<TruncationStrategy>,
    /// Optional content-addressed or external blob containing the full payload.
    pub blob: Option<BlobReference>,
    /// Namespaced truncation metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Redaction already applied to a field.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct RedactionInfo {
    /// Open-vocabulary strategy, such as `omitted`, `masked`, or `hashed`.
    #[builder(into)]
    pub strategy: Option<String>,
    /// Open-vocabulary reason, such as `pii`, `secret`, or `policy`.
    #[builder(into)]
    pub reason: Option<String>,
    /// Machine-readable rule, detector, or entity code.
    #[builder(into)]
    pub code: Option<String>,
    /// Number of redacted spans or removed elements, when known.
    #[serde(default, with = "OptionalInteger")]
    pub count: Option<NonZeroU32>,
    /// Namespaced redaction metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Transformations applied to a field before export.
#[non_exhaustive]
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct FieldModification {
    /// Inline preview and optional reference to the full post-redaction payload.
    pub truncation: Option<TruncationInfo>,
    /// Redactions applied before truncation.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redactions: Vec<RedactionInfo>,
    /// Namespaced transformation metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Local field-path modification map attached directly to an owning object.
///
/// Keys are local paths such as `"text"`, `"reasoning.text"`, or
/// `"arguments.content"` so consolidation never needs to rewrite array indices.
pub type ModifiedFields = BTreeMap<String, FieldModification>;

/// Canonical schema version string for ATIF v2.0.
pub const SCHEMA_VERSION: &str = "ATIF-v2.0";

/// NDJSON document type declared on line 1 (`type: "meta"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocumentType {
    /// Append-only runtime event stream (`.atif-e.jsonl`).
    Events,
    /// Consolidated analytical trajectories document (`.atif.jsonl` / `.atif.tar.zst`).
    Trajectories,
}

/// Top-level NDJSON line envelope shared by `events` and `trajectories` documents.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AtifRecord {
    /// Line 1 document header.
    Meta {
        /// Document metadata and optional directory manifest.
        meta: DocumentMeta,
    },
    /// Runtime event row in an `events` document.
    Event {
        /// Optional correlating session identifier.
        session_id: Option<String>,
        /// Trajectory identifier (required except for `event.session`).
        trajectory_id: Option<String>,
        /// Event payload.
        event: Box<TrajectoryEvent>,
    },
    /// Session summary row in a `trajectories` document.
    Session {
        /// Session identifier.
        session_id: String,
        /// Session metadata and rollups.
        session: Session,
    },
    /// Trajectory header row in a `trajectories` document.
    Trajectory {
        /// Optional correlating session identifier.
        session_id: Option<String>,
        /// Unique trajectory identifier within the document.
        trajectory_id: String,
        /// Trajectory metadata, lineage, and rollups.
        trajectory: Trajectory,
    },
    /// Consolidated step row in a `trajectories` document.
    Step {
        /// Optional correlating session identifier.
        session_id: Option<String>,
        /// Owning trajectory identifier.
        trajectory_id: String,
        /// Consolidated step payload.
        step: Step,
    },
    /// Out-of-band namespaced extension row (valid in both document types).
    Extension {
        /// Optional correlating session identifier.
        session_id: Option<String>,
        /// Optional target trajectory identifier.
        trajectory_id: Option<String>,
        /// Namespaced extension payload.
        extension: ExtensionPayload,
    },
    /// Unrecognized row type from a newer schema, ignored by document readers.
    #[serde(other, skip_serializing)]
    Unknown,
}

/// Line 1 document header payload (`meta`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct DocumentMeta {
    /// Schema version string (`"ATIF-v2.0"`).
    #[builder(into, default = SCHEMA_VERSION.to_owned())]
    pub schema_version: String,
    /// Document kind (`"events"` or `"trajectories"`).
    pub document_type: DocumentType,
    /// RFC 3339 timestamp when this document was written.
    #[builder(into)]
    pub create_time: Option<String>,
    /// Optional head-of-file directory preview of sessions and trajectories.
    pub manifest: Option<DocumentManifest>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Optional directory preview embedded inside `meta.manifest`.
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct DocumentManifest {
    /// Session preview rows.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sessions: Vec<SessionRecord>,
    /// Trajectory preview rows.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trajectories: Vec<TrajectoryRecord>,
}

/// Wire `session` record shape (used in `meta.manifest.sessions` and in-memory docs).
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct SessionRecord {
    /// Fixed record discriminator (`"session"`).
    #[builder(skip = "session".to_owned())]
    #[serde(rename = "type", default = "default_session_type")]
    pub record_type: String,
    /// Session identifier.
    #[builder(into)]
    pub session_id: String,
    /// Session payload.
    pub session: Session,
}

fn default_session_type() -> String {
    "session".to_owned()
}

/// Wire `trajectory` record shape (used in `meta.manifest.trajectories`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct TrajectoryRecord {
    /// Fixed record discriminator (`"trajectory"`).
    #[builder(skip = "trajectory".to_owned())]
    #[serde(rename = "type", default = "default_trajectory_type")]
    pub record_type: String,
    /// Optional correlating session identifier.
    #[builder(into)]
    pub session_id: Option<String>,
    /// Trajectory identifier.
    #[builder(into)]
    pub trajectory_id: String,
    /// Trajectory metadata.
    pub trajectory: Trajectory,
}

fn default_trajectory_type() -> String {
    "trajectory".to_owned()
}

/// Wire `event` record shape for in-memory `AtifEventsDocument`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct EventRecord {
    /// Fixed record discriminator (`"event"`).
    #[builder(skip = "event".to_owned())]
    #[serde(rename = "type", default = "default_event_type")]
    pub record_type: String,
    /// Optional correlating session identifier.
    #[builder(into)]
    pub session_id: Option<String>,
    /// Trajectory identifier (required except for `event.session`).
    #[builder(into)]
    pub trajectory_id: Option<String>,
    /// Event payload.
    pub event: TrajectoryEvent,
}

fn default_event_type() -> String {
    "event".to_owned()
}

/// Wire `extension` record shape for pass-through extension rows.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ExtensionRecord {
    /// Fixed record discriminator (`"extension"`).
    #[builder(skip = "extension".to_owned())]
    #[serde(rename = "type", default = "default_extension_type")]
    pub record_type: String,
    /// Optional correlating session identifier.
    #[builder(into)]
    pub session_id: Option<String>,
    /// Optional target trajectory identifier.
    #[builder(into)]
    pub trajectory_id: Option<String>,
    /// Namespaced extension payload.
    pub extension: ExtensionPayload,
}

fn default_extension_type() -> String {
    "extension".to_owned()
}

/// Canonical in-memory representation of a trajectory together with its steps.
#[derive(Debug, Clone, PartialEq, Builder)]
pub struct TrajectoryWithSteps {
    /// Optional correlating session identifier.
    #[builder(into)]
    pub session_id: Option<String>,
    /// Unique trajectory identifier within the document.
    #[builder(into)]
    pub trajectory_id: String,
    /// Trajectory metadata, lineage, and rollups.
    pub trajectory: Trajectory,
    /// Contiguous consolidated steps in ascending `step_id` order.
    #[builder(default)]
    pub steps: Vec<Step>,
}

/// Canonical in-memory `events` document.
#[derive(Debug, Clone, PartialEq, Builder)]
pub struct AtifEventsDocument {
    /// Document header (`document_type == DocumentType::Events`).
    pub meta: DocumentMeta,
    /// Ordered runtime event records.
    #[builder(default)]
    pub events: Vec<EventRecord>,
    /// Out-of-band extension records.
    #[builder(default)]
    pub extensions: Vec<ExtensionRecord>,
    #[builder(skip)]
    pub(super) future_rows: Option<super::io::FutureRows>,
}

/// Canonical in-memory `trajectories` document.
#[derive(Debug, Clone, PartialEq, Builder)]
pub struct AtifTrajectoriesDocument {
    /// Document header (`document_type == DocumentType::Trajectories`).
    pub meta: DocumentMeta,
    /// Optional session summary rows.
    #[builder(default)]
    pub sessions: Vec<SessionRecord>,
    /// Trajectories in topological emission order (roots first, children chronological).
    #[builder(default)]
    pub trajectories: Vec<TrajectoryWithSteps>,
    /// Out-of-band extension records.
    #[builder(default)]
    pub extensions: Vec<ExtensionRecord>,
    #[builder(skip)]
    pub(super) future_rows: Option<super::io::FutureRows>,
}

/// Caller or actor identity.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct Principal {
    /// Caller/actor identifier.
    #[builder(into)]
    pub identifier: Option<String>,
    /// Namespaced identity attributes.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Session-level metadata and rollups across matching trajectories in a file.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct Session {
    /// Human-readable session title.
    #[builder(into)]
    pub title: Option<String>,
    /// Caller/actor identity.
    pub principal: Option<Principal>,
    /// Earliest `start_time` among matching trajectories in this file.
    #[builder(into)]
    pub start_time: Option<String>,
    /// Latest `end_time` among matching trajectories in this file.
    #[builder(into)]
    pub end_time: Option<String>,
    /// Derived rollup across native steps (`original_trajectory_id == None`).
    pub final_metrics: Option<FinalMetrics>,
    /// Free-form session tags.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Namespaced session metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Trajectory metadata, parent/transitive lineage, harness config, and rollups.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct Trajectory {
    /// Parent trajectory identifier when this trajectory is a child branch.
    #[builder(into)]
    pub parent_trajectory_id: Option<String>,
    /// Why this trajectory branched from its parent (`subagent`, `fork`, `rewind`, `retry`,
    /// `interrupted`, `candidate`, `compaction`, `continuation`, `other`, ...).
    #[builder(into)]
    pub parent_reason: Option<String>,
    /// Parent `"events"` `event_id` where this branch forked.
    #[builder(into)]
    pub parent_event_id: Option<String>,
    /// Parent `Action.action_id` that spawned this child (e.g. subagent launch tool call).
    #[builder(into)]
    pub parent_action_id: Option<String>,
    /// Derived 1-based `step_id` in `parent_trajectory_id`.
    #[serde(default, with = "OptionalInteger")]
    pub parent_step_id: Option<usize>,
    /// True in Delta Mode when unchanged shared prefix steps are omitted.
    pub parent_steps_excluded: Option<bool>,
    /// Transitive ancestor trajectory IDs (`Some([])` on roots, omitted in manifests).
    pub ancestor_trajectory_ids: Option<Vec<String>>,
    /// Direct child trajectory IDs in chronological order.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub child_trajectory_ids: Vec<String>,
    /// Zero-based tree depth (`Some(0)` on roots, omitted in manifests).
    #[serde(default, with = "OptionalInteger")]
    pub trajectory_depth: Option<usize>,

    /// Optional revision/etag when updated over time.
    #[builder(into)]
    pub version: Option<String>,
    /// Human-readable trajectory title.
    #[builder(into)]
    pub title: Option<String>,
    /// Caller/actor identity.
    pub principal: Option<Principal>,
    /// Lifecycle status (`running`, `completed`, `failed`, `cancelled`, `max_steps`, `context_limit`, ...).
    #[builder(into)]
    pub status: Option<String>,
    /// Fatal trajectory-level error when failed or cancelled.
    pub error: Option<ErrorInfo>,
    /// Earliest step `start_time` (or earliest event timestamp).
    #[builder(into)]
    pub start_time: Option<String>,
    /// Latest step/action timestamp (or event timestamp when `step_count == 0`).
    #[builder(into)]
    pub end_time: Option<String>,

    /// Harness and model configuration.
    pub agent: Option<AgentMetadata>,
    /// Runtime environments (`environments[0]` is default).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub environments: Vec<EnvironmentDefinition>,
    /// Count of serialized `"step"` rows for this trajectory.
    #[serde(default, with = "OptionalInteger")]
    pub step_count: Option<usize>,
    /// Starting 1-based `step_id` (omitted when `step_count == 0`).
    #[serde(default, with = "OptionalInteger")]
    pub first_step_id: Option<usize>,
    /// Derived rollup across serialized `"step"` rows and `Action.metrics`.
    pub final_metrics: Option<FinalMetrics>,

    /// Free-form tags.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Human or harness notes.
    #[builder(into)]
    pub notes: Option<String>,
    /// Local field-path modification metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "ModifiedFields::is_empty")]
    pub modified_fields: ModifiedFields,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Top-level extension record payload.
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ExtensionPayload {
    /// Reverse-DNS domain or RFC 3986 URI namespace.
    #[builder(into)]
    pub namespace: String,
    /// Schema-governed JSON object payload.
    #[builder(default)]
    pub data: Map<String, Value>,
}

/// One consolidated turn in a trajectory.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct Step {
    /// Derived 1-based step index in `"trajectories"`; omitted in `"events"`.
    #[serde(default, with = "OptionalInteger")]
    pub step_id: Option<usize>,
    /// Ordered `"events"` `event_id`s folded into this step.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub event_ids: Vec<String>,
    /// Source `trajectory_id` when copied from another trajectory.
    #[builder(into)]
    pub original_trajectory_id: Option<String>,
    /// Lineage reason when copied from another trajectory.
    #[builder(into)]
    pub original_trajectory_reason: Option<String>,

    /// Turn source role (`"system"`, `"user"`, or `"agent"`).
    #[builder(into)]
    pub source: String,
    /// Step-level agent name override.
    #[builder(into)]
    pub agent_name: Option<String>,
    /// RFC 3339 step start timestamp.
    #[builder(into)]
    pub start_time: Option<String>,
    /// RFC 3339 step end timestamp.
    #[builder(into)]
    pub end_time: Option<String>,
    /// Step-level model override.
    pub model: Option<ModelMetadata>,
    /// Context compaction metadata for compaction steps.
    pub compaction: Option<CompactionInfo>,

    /// Interleaved multimodal blocks and `{ type: "action", action_id }` markers.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<ContentPart>,
    /// Colocated actions executed during this step.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<Action>,
    /// Cited sources/grounding references returned for this step.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citations: Vec<Citation>,

    /// Structured step-level error when the step itself failed.
    pub error: Option<ErrorInfo>,
    /// Normalized stop reason (`completed`, `tools`, `cancelled`, `max_tokens`, `context_limit`, `timed_out`, `errored`, `refused`, ...).
    #[builder(into)]
    pub stop_reason: Option<String>,

    /// Inference token, cost, latency, and RL metrics.
    pub metrics: Option<StepMetrics>,
    /// Local field-path modification metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "ModifiedFields::is_empty")]
    pub modified_fields: ModifiedFields,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Interleaved content block inside `Step.content[]`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContentPart {
    /// Derived discriminator (`text`, `reasoning`, `data`, `image`, `audio`, `video`, `document`, `action`).
    #[serde(rename = "type")]
    pub part_type: Option<String>,
    /// Plain text payload (when `type == "text"`).
    pub text: Option<String>,
    /// Reasoning/thinking block (when `type == "reasoning"`).
    pub reasoning: Option<ReasoningContent>,
    /// Structured JSON object payload (when `type == "data"`).
    pub data: Option<Map<String, Value>>,
    /// Media payload reference (when `type` is `image`, `audio`, `video`, or `document`).
    pub source: Option<MediaSource>,
    /// Positional action reference (when `type == "action"`).
    pub action_id: Option<String>,
    /// Local field-path modification metadata.
    #[serde(default, skip_serializing_if = "ModifiedFields::is_empty")]
    pub modified_fields: ModifiedFields,
    /// Reverse-DNS/URI-namespaced metadata.
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ContentPart {
    /// Constructs a `"text"` content part.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            part_type: Some("text".to_owned()),
            text: Some(text.into()),
            ..Self::default()
        }
    }

    /// Constructs a `"reasoning"` content part.
    #[must_use]
    pub fn reasoning(reasoning: ReasoningContent) -> Self {
        Self {
            part_type: Some("reasoning".to_owned()),
            reasoning: Some(reasoning),
            ..Self::default()
        }
    }

    /// Constructs a `"data"` content part.
    #[must_use]
    pub fn data(data: Map<String, Value>) -> Self {
        Self {
            part_type: Some("data".to_owned()),
            data: Some(data),
            ..Self::default()
        }
    }

    /// Constructs a media content part (`image`, `audio`, `video`, or `document`).
    #[must_use]
    pub fn media(source: MediaSource) -> Self {
        let part_type = infer_media_type(&source.blob.media_type).to_owned();
        Self {
            part_type: Some(part_type),
            source: Some(source),
            ..Self::default()
        }
    }

    /// Constructs an `"action"` positional marker.
    #[must_use]
    pub fn action(action_id: impl Into<String>) -> Self {
        Self {
            part_type: Some("action".to_owned()),
            action_id: Some(action_id.into()),
            ..Self::default()
        }
    }

    /// Populates `part_type` from the active payload field if unset.
    pub fn populate_type(&mut self) {
        if self.part_type.is_some() {
            return;
        }
        self.part_type = self.inferred_type().map(str::to_owned);
    }

    /// Infers the ATIF v2.0 `type` discriminator from the populated payload field.
    #[must_use]
    pub fn inferred_type(&self) -> Option<&'static str> {
        if self.text.is_some() {
            Some("text")
        } else if self.reasoning.is_some() {
            Some("reasoning")
        } else if self.data.is_some() {
            Some("data")
        } else if let Some(source) = &self.source {
            Some(infer_media_type(&source.blob.media_type))
        } else if self.action_id.is_some() {
            Some("action")
        } else {
            None
        }
    }

    /// Returns whether this part is eligible for adjacent folding during consolidation.
    #[must_use]
    pub fn is_fold_eligible(&self) -> bool {
        self.modified_fields.is_empty() && self.extensions.is_empty()
    }
}

/// Content part inside `Action.output[]` (same shape as [`ContentPart`] without `action_id`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OutputContentPart {
    /// Derived discriminator (`text`, `reasoning`, `data`, `image`, `audio`, `video`, `document`).
    #[serde(rename = "type")]
    pub part_type: Option<String>,
    /// Plain text payload.
    pub text: Option<String>,
    /// Reasoning/thinking block.
    pub reasoning: Option<ReasoningContent>,
    /// Structured JSON object payload.
    pub data: Option<Map<String, Value>>,
    /// Media payload reference.
    pub source: Option<MediaSource>,
    /// Local field-path modification metadata.
    #[serde(default, skip_serializing_if = "ModifiedFields::is_empty")]
    pub modified_fields: ModifiedFields,
    /// Reverse-DNS/URI-namespaced metadata.
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl OutputContentPart {
    /// Constructs a `"text"` output part.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            part_type: Some("text".to_owned()),
            text: Some(text.into()),
            ..Self::default()
        }
    }

    /// Constructs a `"data"` output part.
    #[must_use]
    pub fn data(data: Map<String, Value>) -> Self {
        Self {
            part_type: Some("data".to_owned()),
            data: Some(data),
            ..Self::default()
        }
    }

    /// Constructs a media output part.
    #[must_use]
    pub fn media(source: MediaSource) -> Self {
        let part_type = infer_media_type(&source.blob.media_type).to_owned();
        Self {
            part_type: Some(part_type),
            source: Some(source),
            ..Self::default()
        }
    }

    /// Populates `part_type` from the active payload field if unset.
    pub fn populate_type(&mut self) {
        if self.part_type.is_some() {
            return;
        }
        self.part_type = if self.text.is_some() {
            Some("text".to_owned())
        } else if self.reasoning.is_some() {
            Some("reasoning".to_owned())
        } else if self.data.is_some() {
            Some("data".to_owned())
        } else {
            self.source
                .as_ref()
                .map(|s| infer_media_type(&s.blob.media_type).to_owned())
        };
    }

    /// Returns whether this part is eligible for adjacent folding during consolidation.
    #[must_use]
    pub fn is_fold_eligible(&self) -> bool {
        self.modified_fields.is_empty() && self.extensions.is_empty()
    }
}

/// Infers `image` / `audio` / `video` / `document` from an IANA `media_type`.
#[must_use]
pub fn infer_media_type(media_type: &str) -> &'static str {
    let lower = media_type.trim().to_ascii_lowercase();
    if lower.starts_with("image/") {
        "image"
    } else if lower.starts_with("audio/") {
        "audio"
    } else if lower.starts_with("video/") {
        "video"
    } else {
        "document"
    }
}

/// Reasoning/thinking content block.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ReasoningContent {
    /// Verbatim chain-of-thought or summary text; omitted when redacted by provider.
    #[builder(into)]
    pub text: Option<String>,
    /// True for provider/model summaries (e.g. `OpenAI` `summary_text`).
    pub summarized: Option<bool>,
    /// Verification signature or encrypted payload.
    #[builder(into)]
    pub signature: Option<String>,
}

/// Media payload reference (`BlobReference` + optional `duration_sec`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Builder, Serialize, Deserialize)]
pub struct MediaSource {
    /// Underlying content-addressed or URI-addressed blob reference.
    #[serde(flatten)]
    pub blob: BlobReference,
    /// Optional audio/video duration in seconds.
    pub duration_sec: Option<f64>,
}

/// In-trajectory context compaction metadata (`Step.compaction`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct CompactionInfo {
    /// Trigger kind (`limit`, `manual`, `agent`, `subagent_handoff`, `pruning`, `injection`, ...).
    #[builder(into)]
    pub trigger: Option<String>,
    /// Boundary semantics (`replace`, `truncate`, `append`, ...).
    #[builder(into)]
    pub boundary: Option<String>,
    /// First `"events"` `event_id` in the compacted range.
    #[builder(into)]
    pub event_id_start: Option<String>,
    /// Last `"events"` `event_id` in the compacted range.
    #[builder(into)]
    pub event_id_end: Option<String>,
    /// Derived 1-based start `step_id`.
    #[serde(default, with = "OptionalInteger")]
    pub step_id_start: Option<usize>,
    /// Derived 1-based end `step_id`.
    #[serde(default, with = "OptionalInteger")]
    pub step_id_end: Option<usize>,
    /// Summary or handoff prompt replacing compacted history.
    #[builder(into)]
    pub summary: Option<String>,
    /// Token count before compaction.
    #[serde(default, with = "OptionalInteger")]
    pub tokens_before: Option<u64>,
    /// Token count after compaction.
    #[serde(default, with = "OptionalInteger")]
    pub tokens_after: Option<u64>,
    /// Child `trajectory_id` when compaction ran as `parent_reason: "compaction"`.
    #[builder(into)]
    pub compaction_trajectory_id: Option<String>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Colocated tool/environment action invocation and execution result.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct Action {
    /// Unique action identifier within `trajectory_id`.
    #[builder(into)]
    pub action_id: String,
    /// Ordered `"events"` `event_id`s contributing to this action.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub event_ids: Vec<String>,
    /// Action category (`tool`, `system`, `user_interaction`, `policy`, `internal`, ...).
    #[serde(rename = "type")]
    #[builder(into)]
    pub action_type: Option<String>,
    /// Enclosing `action_id` for nested/batched sub-actions.
    #[builder(into)]
    pub parent_action_id: Option<String>,

    /// Execution plane (`client`, `environment`, `provider`, `external`).
    #[builder(into)]
    pub executor: Option<String>,
    /// Target `EnvironmentDefinition.name` in `Trajectory.environments[]`.
    #[builder(into)]
    pub environment_name: Option<String>,

    /// Correlates background task launch, poll, send-input, and completion actions.
    #[builder(into)]
    pub task_id: Option<String>,
    /// True when spawning a background task that outlives this step.
    pub task_detached: Option<bool>,
    /// True on tool error or non-zero exit status (sticky during merge).
    pub errored: Option<bool>,
    /// Structured action error; setting `error` implies sticky `errored = true`.
    pub error: Option<ErrorInfo>,

    /// Raw tool name (required in `"trajectories"`; optional on `"events"` output updates).
    #[builder(into)]
    pub name: Option<String>,
    /// Optional ARD URN (`urn:air:...`) or tool URI.
    #[builder(into)]
    pub uri: Option<String>,
    /// Invocation arguments JSON object.
    pub arguments: Option<Map<String, Value>>,
    /// Human or policy approval metadata.
    pub approval: Option<ApprovalInfo>,
    /// Multimodal action output parts.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output: Vec<OutputContentPart>,
    /// Optional harness-agnostic semantic overlay.
    pub canonical: Option<CanonicalAction>,

    /// Model metadata when the tool performs an internal LLM call.
    pub model: Option<ModelMetadata>,
    /// Token/cost metrics for tool-internal LLM calls.
    pub metrics: Option<StepMetrics>,
    /// RFC 3339 execution start timestamp.
    #[builder(into)]
    pub start_time: Option<String>,
    /// RFC 3339 execution end timestamp.
    #[builder(into)]
    pub end_time: Option<String>,
    /// Local field-path modification metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "ModifiedFields::is_empty")]
    pub modified_fields: ModifiedFields,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Human or policy approval decision record.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ApprovalInfo {
    /// Decision (`approved`, `rejected`, `timeout`).
    #[builder(into)]
    pub decision: String,
    /// Issuing authority (`user`, `agent`, `policy`).
    #[builder(into)]
    pub authority: String,
    /// Optional human-readable rationale.
    #[builder(into)]
    pub reason: Option<String>,
    /// Optional reviewer identifier.
    #[builder(into)]
    pub reviewer: Option<String>,
    /// RFC 3339 decision timestamp.
    #[builder(into)]
    pub decision_time: Option<String>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Orthogonal MCP provenance attached to a [`CanonicalAction`].
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct CanonicalMcpProvenance {
    /// Originating MCP server name.
    #[builder(into)]
    pub server_name: Option<String>,
    /// Tool name on the MCP server.
    #[builder(into)]
    pub tool_name: Option<String>,
    /// Optional ARD URN for the MCP server.
    #[builder(into)]
    pub server_identifier: Option<String>,
}

/// Canonical shell command overlay (`canonical.shell_command`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct CanonicalShellCommand {
    /// Background task or persistent shell identifier.
    #[builder(into)]
    pub task_id: Option<String>,
    /// Working directory.
    #[builder(into)]
    pub cwd: Option<String>,
    /// Command line text.
    #[builder(into)]
    pub command: Option<String>,
    /// Process exit code.
    #[serde(default, with = "OptionalInteger")]
    pub exit_code: Option<i32>,
    /// Execution timeout in seconds.
    pub timeout_sec: Option<f64>,
}

/// Canonical file read overlay (`canonical.file_read`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct CanonicalFileRead {
    /// Scope (`workspace`, etc.).
    #[builder(into)]
    pub scope: Option<String>,
    /// Target file path.
    #[builder(into)]
    pub path: Option<String>,
    /// First requested line, inclusive and one-based.
    #[serde(default, with = "OptionalInteger")]
    pub line_start: Option<u32>,
    /// Last requested line, inclusive and one-based.
    #[serde(default, with = "OptionalInteger")]
    pub line_end: Option<u32>,
    /// SHA-256 URN of the file version read.
    #[builder(into)]
    pub digest: Option<String>,
}

/// Canonical file write/edit overlay (`canonical.file_write`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct CanonicalFileWrite {
    /// Logical storage scope.
    #[builder(into)]
    pub scope: Option<String>,
    /// Target file path.
    #[builder(into)]
    pub path: Option<String>,
    /// Write operation (`create`, `edit`, or `append`).
    #[builder(into)]
    pub operation: Option<String>,
    /// Patch or diff for the write.
    #[builder(into)]
    pub diff: Option<String>,
    /// Number of lines added.
    #[serde(default, with = "OptionalInteger")]
    pub lines_added: Option<u32>,
    /// Number of lines deleted.
    #[serde(default, with = "OptionalInteger")]
    pub lines_deleted: Option<u32>,
    /// SHA-256 URN of the file before the write.
    #[builder(into)]
    pub before_digest: Option<String>,
    /// SHA-256 URN of the file after the write.
    #[builder(into)]
    pub after_digest: Option<String>,
}

/// Canonical subagent delegation overlay (`canonical.subagent`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct CanonicalSubagent {
    /// Same-file or warehouse child `trajectory_id`.
    #[builder(into)]
    pub trajectory_id: Option<String>,
    /// Optional external URI.
    #[builder(into)]
    pub uri: Option<String>,
    /// Subagent role or template name.
    #[builder(into)]
    pub agent_name: Option<String>,
    /// Resource identifier for the subagent.
    #[builder(into)]
    pub agent_identifier: Option<String>,
    /// Task prompt delegated to the subagent.
    #[builder(into)]
    pub prompt: Option<String>,
    /// Informational usage for the child run.
    pub usage: Option<FinalMetrics>,
}

/// Canonical background task status overlay (`canonical.task_status`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct CanonicalTaskStatus {
    /// Correlated background task identifier.
    #[builder(into)]
    pub task_id: Option<String>,
    /// Whether the invocation waits for the task.
    pub wait: Option<bool>,
    /// Maximum wait in seconds.
    pub wait_timeout_sec: Option<f64>,
}

/// Canonical multi-action batch overlay (`canonical.multi`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct CanonicalMultiAction {
    /// Contained canonical sub-actions.
    pub actions: Option<Vec<CanonicalAction>>,
}

/// Domain-specific namespaced canonical action (`canonical.extension`).
#[derive(Debug, Clone, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct CanonicalExtension {
    /// Reverse-DNS or URI namespace.
    #[builder(into)]
    pub namespace: String,
    /// Optional schema-governed payload object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Map<String, Value>>,
}

/// Optional harness-agnostic semantic overlay on [`Action::canonical`].
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct CanonicalAction {
    /// Derived active variant key (`shell_command`, `file_read`, `subagent`, `mcp_tool`, ...).
    #[serde(rename = "type")]
    #[builder(into)]
    pub action_type: Option<String>,
    /// Explanation supplied by the agent for invoking this action.
    #[builder(into)]
    pub reason: Option<String>,
    /// Orthogonal MCP server/tool provenance.
    pub mcp: Option<CanonicalMcpProvenance>,
    /// Shell command invocation.
    pub shell_command: Option<CanonicalShellCommand>,
    /// File read invocation.
    pub file_read: Option<CanonicalFileRead>,
    /// File write/edit invocation.
    pub file_write: Option<CanonicalFileWrite>,
    /// Subagent delegation invocation.
    pub subagent: Option<CanonicalSubagent>,
    /// Background task status poll.
    pub task_status: Option<CanonicalTaskStatus>,
    /// Multi-action batch (e.g. parallel subagent fan-out).
    pub multi: Option<CanonicalMultiAction>,
    /// Namespaced custom canonical action.
    pub extension: Option<CanonicalExtension>,
    /// Additional ATIF v2.0 canonical action variants preserved verbatim.
    #[builder(default)]
    #[serde(flatten)]
    pub extra_variants: BTreeMap<String, Value>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl CanonicalAction {
    /// Populates `action_type` from the active variant key (or `"mcp_tool"` when only `mcp` is set).
    pub fn populate_type(&mut self) {
        if let Some(actions) = self.multi.as_mut().and_then(|multi| multi.actions.as_mut()) {
            for action in actions {
                action.populate_type();
            }
        }
        if self.action_type.is_some() {
            return;
        }
        self.action_type = self.inferred_type().map(str::to_owned);
    }

    /// Infers the active canonical variant key.
    #[must_use]
    pub fn inferred_type(&self) -> Option<&str> {
        if self.shell_command.is_some() {
            Some("shell_command")
        } else if self.file_read.is_some() {
            Some("file_read")
        } else if self.file_write.is_some() {
            Some("file_write")
        } else if self.subagent.is_some() {
            Some("subagent")
        } else if self.task_status.is_some() {
            Some("task_status")
        } else if self.multi.is_some() {
            Some("multi")
        } else if self.extension.is_some() {
            Some("extension")
        } else if let Some((key, _)) = self.extra_variants.iter().next() {
            Some(key.as_str())
        } else if self.mcp.is_some() {
            Some("mcp_tool")
        } else {
            None
        }
    }
}

/// Step-level LLM inference token, cost, latency, and RL metrics.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct StepMetrics {
    /// Total input tokens (inclusive of `cache_read_tokens` + `cache_write_tokens`).
    #[serde(default, with = "OptionalInteger")]
    pub input_tokens: Option<u64>,
    /// Total output tokens (inclusive of `reasoning_tokens`).
    #[serde(default, with = "OptionalInteger")]
    pub output_tokens: Option<u64>,
    /// Prompt cache read tokens.
    #[serde(default, with = "OptionalInteger")]
    pub cache_read_tokens: Option<u64>,
    /// Prompt cache creation tokens.
    #[serde(default, with = "OptionalInteger")]
    pub cache_write_tokens: Option<u64>,
    /// Billed thinking/reasoning subset of `output_tokens`.
    #[serde(default, with = "OptionalInteger")]
    pub reasoning_tokens: Option<u64>,
    /// Inference cost in USD.
    pub cost_usd: Option<f64>,
    /// Cost provenance (`"reported"` or `"estimated"`).
    #[builder(into)]
    pub cost_source: Option<String>,

    /// Low-level HTTP/SDK transport retries within this step.
    #[serde(default, with = "OptionalInteger")]
    pub retry_count: Option<u64>,
    /// Request sent to first model token received, in milliseconds.
    pub time_to_first_token_ms: Option<f64>,
    /// Total LLM inference wall time, in milliseconds.
    pub duration_ms: Option<f64>,
    /// Provider inference ID (e.g. Anthropic `message.id`, `OpenAI` `response_id`).
    #[builder(into)]
    pub response_id: Option<String>,

    /// Prompt token IDs for RL training rollouts.
    #[builder(default)]
    #[serde(default, with = "IntegerList", skip_serializing_if = "Vec::is_empty")]
    pub prompt_token_ids: Vec<i64>,
    /// Completion token IDs for RL training rollouts.
    #[builder(default)]
    #[serde(default, with = "IntegerList", skip_serializing_if = "Vec::is_empty")]
    pub completion_token_ids: Vec<i64>,
    /// Completion log probabilities.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logprobs: Vec<f64>,

    /// Optional per-model/per-modality token breakdown.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub granular: Vec<GranularTokenUsage>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl StepMetrics {
    /// Returns whether all metric fields are unset/empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.input_tokens.is_none()
            && self.output_tokens.is_none()
            && self.cache_read_tokens.is_none()
            && self.cache_write_tokens.is_none()
            && self.reasoning_tokens.is_none()
            && self.cost_usd.is_none()
            && self.cost_source.is_none()
            && self.retry_count.is_none()
            && self.time_to_first_token_ms.is_none()
            && self.duration_ms.is_none()
            && self.response_id.is_none()
            && self.prompt_token_ids.is_empty()
            && self.completion_token_ids.is_empty()
            && self.logprobs.is_empty()
            && self.granular.is_empty()
            && self.extensions.is_empty()
    }
}

/// Trajectory-level or session-level rolled-up metrics.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct FinalMetrics {
    /// Total inclusive input tokens.
    #[serde(default, with = "OptionalInteger")]
    pub total_input_tokens: Option<u64>,
    /// Total inclusive output tokens.
    #[serde(default, with = "OptionalInteger")]
    pub total_output_tokens: Option<u64>,
    /// Total cache read tokens.
    #[serde(default, with = "OptionalInteger")]
    pub total_cache_read_tokens: Option<u64>,
    /// Total cache write tokens.
    #[serde(default, with = "OptionalInteger")]
    pub total_cache_write_tokens: Option<u64>,
    /// Total reasoning tokens.
    #[serde(default, with = "OptionalInteger")]
    pub total_reasoning_tokens: Option<u64>,
    /// All-or-nothing total USD cost.
    pub total_cost_usd: Option<f64>,
    /// Uniform cost source when `total_cost_usd` is emitted.
    #[builder(into)]
    pub cost_source: Option<String>,
    /// Total serialized steps in scope.
    #[serde(default, with = "OptionalInteger")]
    pub total_steps: Option<u64>,
    /// Total LLM calls across steps and tool-internal `Action.metrics`.
    #[serde(default, with = "OptionalInteger")]
    pub total_llm_calls: Option<u64>,
    /// `end_time - start_time` in milliseconds.
    pub total_duration_ms: Option<f64>,
    /// Optional per-model/per-modality token breakdown.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub granular: Vec<GranularTokenUsage>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Per-model or per-modality token usage slice.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct GranularTokenUsage {
    /// Model identifier.
    #[builder(into)]
    pub model_name: Option<String>,
    /// Modality (`text`, `image`, `audio`, `video`, `document`).
    #[builder(into)]
    pub modality: Option<String>,
    /// Total input tokens for this slice.
    #[serde(default, with = "OptionalInteger")]
    pub input_tokens: Option<u64>,
    /// Total output tokens for this slice.
    #[serde(default, with = "OptionalInteger")]
    pub output_tokens: Option<u64>,
    /// Cache read tokens for this slice.
    #[serde(default, with = "OptionalInteger")]
    pub cache_read_tokens: Option<u64>,
    /// Cache write tokens for this slice.
    #[serde(default, with = "OptionalInteger")]
    pub cache_write_tokens: Option<u64>,
    /// Reasoning tokens for this slice.
    #[serde(default, with = "OptionalInteger")]
    pub reasoning_tokens: Option<u64>,
    /// Cost in USD for this slice.
    pub cost_usd: Option<f64>,
}

/// Agent harness configuration (`Trajectory.agent`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct AgentMetadata {
    /// Harness or agent name (e.g. `"claude-code"`, `"codex-cli"`).
    #[builder(into)]
    pub name: Option<String>,
    /// Harness version string.
    #[builder(into)]
    pub version: Option<String>,
    /// Multi-agent role (e.g. `"coordinator"`, `"reviewer"`).
    #[builder(into)]
    pub role: Option<String>,
    /// Optional ARD URN (`urn:air:...`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// Default model configuration.
    pub model: Option<ModelMetadata>,
    /// System instructions (inline preview when truncated).
    #[builder(into)]
    pub system_instructions: Option<String>,
    /// Discovered skills catalog.
    pub skills: Option<Vec<SkillDefinition>>,
    /// Configured MCP servers catalog.
    pub mcp_servers: Option<Vec<McpServerDefinition>>,
    /// Configured subagent templates catalog.
    pub subagents: Option<Vec<SubagentDefinition>>,
    /// MCP-aligned tool definitions catalog.
    pub tools: Option<Vec<ToolDefinition>>,
    /// Local field-path modification metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "ModifiedFields::is_empty")]
    pub modified_fields: ModifiedFields,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Model configuration (`AgentMetadata.model`, `Step.model`, `Action.model`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// Model identifier (e.g. `"claude-sonnet-4-5"`, `"gpt-5"`).
    #[builder(into)]
    pub name: Option<String>,
    /// Provider name (e.g. `"anthropic"`, `"openai"`, `"google"`).
    #[builder(into)]
    pub provider: Option<String>,
    /// Optional model version/snapshot.
    #[builder(into)]
    pub version: Option<String>,
    /// Qualitative reasoning effort tier (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, ...).
    #[builder(into)]
    pub reasoning_effort: Option<String>,
    /// Numeric reasoning token budget or ratio.
    pub reasoning_budget: Option<f64>,
    /// Model context window size in tokens.
    #[serde(default, with = "OptionalInteger")]
    pub context_window_tokens: Option<u64>,
    /// Supported modalities (`text`, `image`, `audio`, `video`, `document`).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supported_modalities: Vec<String>,
    /// Decoding parameters (`temperature`, `top_p`, `max_output_tokens`, ...).
    pub parameters: Option<Map<String, Value>>,
    /// Optional ARD URN (`urn:air:...`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Provider-neutral MCP-aligned tool schema (`AgentMetadata.tools[]`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool name matching `Action.name`.
    #[builder(into)]
    pub name: String,
    /// Human-readable UI title.
    #[builder(into)]
    pub title: Option<String>,
    /// Natural-language description.
    #[builder(into)]
    pub description: Option<String>,
    /// JSON Schema for input parameters.
    pub input_schema: Option<Map<String, Value>>,
    /// Optional JSON Schema for structured output.
    pub output_schema: Option<Map<String, Value>>,
    /// MCP hint annotations.
    pub annotations: Option<Map<String, Value>>,
    /// Default execution plane (`client`, `environment`, `provider`, `external`).
    #[builder(into)]
    pub executor: Option<String>,
    /// Originating `McpServerDefinition.name` when provided via MCP.
    #[builder(into)]
    pub mcp_server: Option<String>,
    /// Optional ARD URN (`urn:air:...`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Runtime workspace/sandbox environment description (`Trajectory.environments[]`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct EnvironmentDefinition {
    /// Local key referenced by `Action.environment_name`.
    #[builder(into)]
    pub name: Option<String>,
    /// Operating system (`linux`, `macos`, `windows`).
    #[builder(into)]
    pub os: Option<String>,
    /// Operating system version.
    #[builder(into)]
    pub os_version: Option<String>,
    /// CPU architecture (`x86_64`, `arm64`).
    #[builder(into)]
    pub arch: Option<String>,
    /// Working directory.
    #[builder(into)]
    pub cwd: Option<String>,
    /// Default shell.
    #[builder(into)]
    pub shell: Option<String>,
    /// Optional ARD URN (`urn:air:...`).
    #[builder(into)]
    pub identifier: Option<String>,
    /// Sandbox configuration.
    pub sandbox: Option<SandboxInfo>,
    /// Version-control state.
    pub vcs: Option<VcsInfo>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Runtime sandbox configuration (`EnvironmentDefinition.sandbox`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct SandboxInfo {
    /// Sandbox type (`docker`, `seatbelt`, `landlock`, `daytona`, `modal`, ...).
    #[serde(rename = "type")]
    #[builder(into)]
    pub sandbox_type: Option<String>,
    /// Container or VM image reference.
    #[builder(into)]
    pub image: Option<String>,
    /// Whether outbound network access is restricted.
    pub network_restricted: Option<bool>,
    /// Whether filesystem access is restricted.
    pub filesystem_restricted: Option<bool>,
    /// Explicitly writable root paths.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub writable_roots: Vec<String>,
    /// Approval mode (`on-request`, `never`, `auto-edit`, ...).
    #[builder(into)]
    pub approval_mode: Option<String>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Version-control state (`EnvironmentDefinition.vcs`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct VcsInfo {
    /// VCS system (`git`, `jj`, `hg`, `perforce`, `other`, ...).
    #[builder(into)]
    pub system: Option<String>,
    /// Repository remote URI.
    #[builder(into)]
    pub repo_uri: Option<String>,
    /// Repository root directory.
    #[builder(into)]
    pub root_dir: Option<String>,
    /// Active branch or bookmark.
    #[builder(into)]
    pub branch: Option<String>,
    /// Checked-out commit or change ID.
    #[builder(into)]
    pub commit: Option<String>,
    /// Whether the working tree has uncommitted changes.
    pub dirty: Option<bool>,
    /// Optional uncommitted diff patch blob.
    pub diff: Option<BlobReference>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Discovered skill catalog entry (`AgentMetadata.skills[]`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct SkillDefinition {
    /// Skill name.
    #[builder(into)]
    pub name: String,
    /// Human-readable description.
    #[builder(into)]
    pub description: Option<String>,
    /// Skill version.
    #[builder(into)]
    pub version: Option<String>,
    /// Path or URI to skill definition.
    #[builder(into)]
    pub uri: Option<String>,
    /// Optional ARD URN.
    #[builder(into)]
    pub identifier: Option<String>,
    /// Skill type.
    #[serde(rename = "type")]
    #[builder(into)]
    pub skill_type: Option<String>,
    /// Optional archived skill bundle blob.
    pub source: Option<BlobReference>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Configured MCP server catalog entry (`AgentMetadata.mcp_servers[]`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct McpServerDefinition {
    /// Local server name.
    #[builder(into)]
    pub name: String,
    /// Transport (`stdio`, `sse`, `streamable_http`, `in_process`, ...).
    #[builder(into)]
    pub transport: Option<String>,
    /// Remote server URI.
    #[builder(into)]
    pub uri: Option<String>,
    /// Executable command for stdio servers.
    #[builder(into)]
    pub command: Option<String>,
    /// Command arguments for stdio servers.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Server version string.
    #[builder(into)]
    pub version: Option<String>,
    /// Optional ARD URN.
    #[builder(into)]
    pub identifier: Option<String>,
    /// Tool names exposed by this server.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<String>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Configured subagent template catalog entry (`AgentMetadata.subagents[]`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct SubagentDefinition {
    /// Subagent template name.
    #[builder(into)]
    pub name: String,
    /// Human-readable description.
    #[builder(into)]
    pub description: Option<String>,
    /// Default model name.
    #[builder(into)]
    pub model_name: Option<String>,
    /// System instructions (inline preview when truncated).
    #[builder(into)]
    pub system_instructions: Option<String>,
    /// Allowed tool names.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    /// Optional ARD URN.
    #[builder(into)]
    pub identifier: Option<String>,
    /// Local field-path modification metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "ModifiedFields::is_empty")]
    pub modified_fields: ModifiedFields,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Explicit rewind, retry, or branch jump on a [`TrajectoryEvent`].
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Builder, Serialize, Deserialize)]
pub struct EventBranch {
    /// Last preserved `event_id` on the trunk; omit to branch from root.
    #[builder(into)]
    pub after_event_id: Option<String>,
    /// Optional branch reason (`rewind`, `retry`, `interrupted`, ...).
    #[builder(into)]
    pub reason: Option<String>,
}

/// Runtime event payload inside an `EventRecord` (`.atif-e.jsonl`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct TrajectoryEvent {
    /// Event identifier unique within `trajectory_id` (or `session_id` for `session` events).
    #[builder(into)]
    pub event_id: String,
    /// Explicit rewind/retry/branch jump (omitted on linear events).
    pub branch: Option<EventBranch>,
    /// Optional 1-based monotonic sequence number.
    #[serde(default, with = "OptionalInteger")]
    pub seq: Option<u64>,
    /// RFC 3339 event timestamp.
    #[builder(into)]
    pub timestamp: String,
    /// Provider turn/inference ID for grouping slices into one `Step`.
    #[builder(into)]
    pub response_id: Option<String>,

    /// Session metadata/extensions patch.
    pub session: Option<SessionPatch>,
    /// Trajectory metadata/status/agent/environment patch.
    pub trajectory: Option<TrajectoryPatch>,
    /// Raw step slice or user/system/compaction turn.
    pub step: Option<Step>,
    /// Standalone action declaration or output/enrichment update.
    pub action: Option<Action>,
    /// Transport/event-scoped metadata (not copied to consolidated steps/actions).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Incremental session metadata patch (`TrajectoryEvent.session`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct SessionPatch {
    /// Session title.
    #[builder(into)]
    pub title: Option<String>,
    /// Caller/actor identity.
    pub principal: Option<Principal>,
    /// Session tags.
    pub tags: Option<Vec<String>>,
    /// Explicit vendor-reported totals.
    pub final_metrics: Option<FinalMetrics>,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

/// Incremental trajectory metadata patch (`TrajectoryEvent.trajectory`).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Builder, Serialize, Deserialize)]
pub struct TrajectoryPatch {
    /// Parent trajectory ID.
    #[builder(into)]
    pub parent_trajectory_id: Option<String>,
    /// Lineage reason.
    #[builder(into)]
    pub parent_reason: Option<String>,
    /// Parent event ID.
    #[builder(into)]
    pub parent_event_id: Option<String>,
    /// Parent action ID.
    #[builder(into)]
    pub parent_action_id: Option<String>,
    /// Delta Mode flag.
    pub parent_steps_excluded: Option<bool>,
    /// Revision/etag.
    #[builder(into)]
    pub version: Option<String>,
    /// Trajectory title.
    #[builder(into)]
    pub title: Option<String>,
    /// Caller/actor identity.
    pub principal: Option<Principal>,
    /// Trajectory lifecycle status.
    #[builder(into)]
    pub status: Option<String>,
    /// Fatal trajectory error.
    pub error: Option<ErrorInfo>,
    /// Partial or full agent configuration.
    pub agent: Option<AgentMetadata>,
    /// Environment definitions (upserted by `name`).
    pub environments: Option<Vec<EnvironmentDefinition>>,
    /// Explicit vendor-reported totals.
    pub final_metrics: Option<FinalMetrics>,
    /// Trajectory tags.
    pub tags: Option<Vec<String>>,
    /// Human or harness notes.
    #[builder(into)]
    pub notes: Option<String>,
    /// Local field-path modification metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "ModifiedFields::is_empty")]
    pub modified_fields: ModifiedFields,
    /// Reverse-DNS/URI-namespaced metadata.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}
