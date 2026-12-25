//! Projection from [`mpx_graph::CallRecord`] and [`mpx_graph::MessageGraph`] sessions
//! into ATIF v2.0 `events` documents (`.atif-e.jsonl`).

use std::collections::{HashMap, HashSet};

use bon::Builder;
use mpx_graph::{CallMetrics, CallRecord, ThreadRole};
use mpx_model::Extensions;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Result;

use super::{
    project::{ProjectOptions, SessionInput, project_call, project_sessions},
    truncate::TruncationConfig,
    wire::{
        Action, AgentMetadata, AtifEventsDocument, DocumentMeta, DocumentType, EventBranch,
        EventRecord, SCHEMA_VERSION, SessionPatch, Step, TrajectoryEvent, TrajectoryPatch,
        TrajectoryWithSteps,
    },
};

pub(super) const MPX_EVENT_NAMESPACE: &str = "mpx.event";

// A rewind shares the trunk's event stream, so a trajectory patch would
// overwrite metadata on every branch. Carry the branch's own metadata on
// its first divergent event. Only repeat the agent catalog if it changed.
#[derive(Serialize, Deserialize)]
pub(super) struct ProjectedBranch {
    pub trajectory_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent: Option<AgentMetadata>,
    #[serde(default, skip_serializing_if = "Extensions::is_empty")]
    pub extensions: Extensions,
}

impl ProjectedBranch {
    pub(super) fn from_event(event: &TrajectoryEvent) -> Option<Self> {
        let fields = event.extensions.namespace(MPX_EVENT_NAMESPACE)?;
        Self::deserialize(fields.get("branch")?).ok()
    }
}

/// Options controlling `CallRecord` / `MessageGraph` -> ATIF v2.0 `events` emission.
#[derive(Debug, Clone, PartialEq, Eq, Builder)]
pub struct EventsOptions {
    /// Include terminal interruptions by default, preserving partial replies.
    #[builder(default = mpx_graph::TipPolicy::IncludeInterrupted)]
    pub tip_policy: mpx_graph::TipPolicy,
    /// Attach `mpx.evidence` links to projected steps and actions.
    #[builder(default = true)]
    pub include_evidence_extensions: bool,
    /// Optional RFC 3339 `meta.create_time` override.
    #[builder(into)]
    pub create_time: Option<String>,
}

impl Default for EventsOptions {
    fn default() -> Self {
        Self::builder().build()
    }
}

// A step spans its declaration and any tool results split into separate
// events. Delegation points at the declaration. A fork retains the results.
#[derive(Clone, Copy)]
struct StepEvents {
    first: usize,
    last: usize,
}

const EPOCH_TIMESTAMP: &str = "1970-01-01T00:00:00Z";

/// Projects a single [`CallRecord`] into an ordered sequence of ATIF v2.0 `EventRecord`s.
///
/// Emits:
/// 1. A `{ trajectory }` metadata/config patch (agent, model, tools, and delegated parent lineage)
/// 2. Prompt history `{ step }` / `{ action }` events from `record.request.messages`
/// 3. The assistant response `{ step }` (or error/cancelled step) from `record.outcome`
///
/// Event IDs follow ATIF v2.0's 1-to-K fan-out convention (`"<call_id>#1"`, ..., `"<call_id>"`
/// last) so later references to `<call_id>` resolve cleanly.
/// Agent events use call-scoped correlation IDs so separately projected calls
/// can be appended to the same trajectory. Step metrics retain provider IDs.
///
/// # Errors
/// Returns an error if graph projection or timestamp formatting fails.
pub fn project_call_record_events(
    session_id: Option<&str>,
    trajectory_id: &str,
    record: &CallRecord,
    enrichment: Option<&CallMetrics>,
    options: &EventsOptions,
) -> Result<Vec<EventRecord>> {
    let projected = project_call(
        session_id,
        trajectory_id,
        record,
        enrichment,
        &projection_options(options),
    )?;
    let meta = projected.trajectory;
    let timestamp = meta
        .start_time
        .or_else(|| meta.end_time.clone())
        .or_else(|| options.create_time.clone())
        .unwrap_or_else(|| EPOCH_TIMESTAMP.to_owned());
    let mut header = TrajectoryPatch::builder()
        .maybe_agent(meta.agent)
        .maybe_title(meta.title)
        .extensions(meta.extensions)
        .build();
    if let Some(ThreadRole::Delegated { parent }) = record.thread.as_ref().map(|t| &t.role) {
        header.parent_trajectory_id = Some(parent.clone());
        header.parent_reason = Some("subagent".to_owned());
    }

    let mut events = Vec::new();
    let mut writer = TrajectoryEvents::start(
        &mut events,
        session_id,
        trajectory_id,
        Some(&record.id),
        timestamp,
        header,
    );
    writer.steps(projected.steps, &mut Vec::new(), None);
    // The terminal ID names the call so subsequent records can reference it.
    if let Some(last) = events.last_mut() {
        last.event.event_id.clone_from(&record.id);
        if let Some(end) = meta.end_time {
            last.event.timestamp = end;
        }
    }
    Ok(events)
}

fn projection_options(options: &EventsOptions) -> ProjectOptions {
    ProjectOptions::builder()
        .tip_policy(options.tip_policy)
        .delta_mode(false)
        .include_manifest(false)
        .include_evidence_extensions(options.include_evidence_extensions)
        .truncation(TruncationConfig::disabled())
        .maybe_create_time(options.create_time.clone())
        .build()
}

/// Projects one or more MPX sessions (`MessageGraph` + enrichment) into an ATIF v2.0 `events`
/// document (`.atif-e.jsonl`) that round-trips through [`super::consolidate_events`].
///
/// Rewind, retry, and interrupted branches are emitted before the winning trunk suffix using
/// explicit `event.branch` jumps (`after_event_id`) so consolidation reconstructs both the
/// winning trunk and off-trunk Delta branches without duplicating shared prefixes.
///
/// # Errors
/// Returns an error if projection or timestamp formatting fails.
pub fn project_session_events(
    inputs: &[SessionInput<'_>],
    options: &EventsOptions,
) -> Result<AtifEventsDocument> {
    let proj_opts = projection_options(options);
    let (trajs_doc, _) = project_sessions(inputs, &proj_opts)?;

    // Group sibling rewind, retry, and interrupted branches under their parent trunk so each
    // logical trajectory emits one branching event stream. Delegated subagents remain distinct
    // trajectories with `parent_*` lineage patches.
    let mut children_by_trunk = HashMap::<String, Vec<_>>::new();
    let mut trunks = Vec::new();
    for tws in trajs_doc.trajectories {
        if matches!(
            tws.trajectory.parent_reason.as_deref(),
            Some("rewind" | "retry" | "interrupted")
        ) && let Some(pid) = &tws.trajectory.parent_trajectory_id
        {
            let shared = tws.trajectory.parent_step_id.unwrap_or(0);
            if shared < tws.steps.len() {
                children_by_trunk
                    .entry(pid.clone())
                    .or_default()
                    .push((shared, tws));
            }
        } else {
            trunks.push(tws);
        }
    }

    let mut events = Vec::new();
    let mut step_events = HashMap::new();
    for trunk in trunks {
        let branches = children_by_trunk
            .remove(&trunk.trajectory_id)
            .unwrap_or_default();
        emit_trunk(&mut events, &mut step_events, trunk, branches, options)?;
    }

    // A stream without capture IDs cannot deduplicate a call across alternate tool outcomes.
    if !options.include_evidence_extensions {
        for record in trajs_doc.sessions {
            let session = record.session;
            let Some(metrics) = session.final_metrics else {
                continue;
            };
            let timestamp = session
                .end_time
                .or(session.start_time)
                .or_else(|| options.create_time.clone())
                .unwrap_or_else(|| EPOCH_TIMESTAMP.to_owned());
            let seq = events.len() as u64 + 1;
            events.push(
                EventRecord::builder()
                    .session_id(record.session_id)
                    .event(
                        TrajectoryEvent::builder()
                            .event_id(format!("ev-{seq}"))
                            .seq(seq)
                            .timestamp(timestamp)
                            .session(SessionPatch::builder().final_metrics(metrics).build())
                            .build(),
                    )
                    .build(),
            );
        }
    }

    Ok(AtifEventsDocument::builder()
        .meta(
            DocumentMeta::builder()
                .schema_version(SCHEMA_VERSION)
                .document_type(DocumentType::Events)
                .maybe_create_time(options.create_time.clone())
                .build(),
        )
        .events(events)
        .extensions(trajs_doc.extensions)
        .build())
}

fn emit_trunk(
    events: &mut Vec<EventRecord>,
    step_events: &mut HashMap<String, Vec<StepEvents>>,
    trunk: TrajectoryWithSteps,
    mut branches: Vec<(usize, TrajectoryWithSteps)>,
    options: &EventsOptions,
) -> Result<()> {
    let meta = trunk.trajectory;
    let launch = meta
        .parent_trajectory_id
        .as_ref()
        .zip(meta.parent_step_id)
        .and_then(|(id, step)| step_events.get(id)?.get(step.checked_sub(1)?))
        .map(|span| &events[span.first]);
    for (_, branch) in &mut branches {
        if branch.trajectory.agent == meta.agent {
            branch.trajectory.agent = None;
        }
    }
    let header = TrajectoryPatch::builder()
        .maybe_parent_trajectory_id(
            launch
                .and_then(|record| record.trajectory_id.clone())
                .or(meta.parent_trajectory_id),
        )
        .maybe_parent_reason(meta.parent_reason)
        .maybe_parent_event_id(launch.map(|record| record.event.event_id.clone()))
        .maybe_parent_action_id(meta.parent_action_id)
        .maybe_title(meta.title)
        .maybe_agent(meta.agent)
        .environments(meta.environments)
        .tags(meta.tags)
        .maybe_notes(meta.notes)
        .extensions(meta.extensions)
        .build();
    let timestamp = meta
        .start_time
        .or_else(|| meta.end_time.clone())
        .or_else(|| options.create_time.clone())
        .unwrap_or_else(|| EPOCH_TIMESTAMP.to_owned());
    let mut writer = TrajectoryEvents::start(
        events,
        trunk.session_id.as_deref(),
        &trunk.trajectory_id,
        None,
        timestamp,
        header,
    );

    // Advance the trunk to each fork, then jump back after the displaced tail.
    branches.sort_by_key(|(shared, _)| *shared);
    let mut trunk_spans = Vec::with_capacity(trunk.steps.len());
    let mut steps = trunk.steps.into_iter();
    for (shared, branch) in branches {
        writer.steps(
            steps.by_ref().take(shared - trunk_spans.len()),
            &mut trunk_spans,
            None,
        );
        let fork_after = trunk_spans
            .last()
            .map(|span| writer.events[span.last].event.event_id.clone());
        let metadata = ProjectedBranch {
            trajectory_id: branch.trajectory_id.clone(),
            title: branch.trajectory.title,
            agent: branch.trajectory.agent,
            extensions: branch.trajectory.extensions,
        };
        let mut branch_spans = trunk_spans.clone();
        writer.steps(
            branch.steps.into_iter().skip(shared),
            &mut branch_spans,
            Some(serde_json::to_value(metadata)?),
        );
        step_events.insert(branch.trajectory_id, branch_spans);
        writer.pending_branch = Some(
            EventBranch::builder()
                .maybe_after_event_id(fork_after)
                .maybe_reason(branch.trajectory.parent_reason)
                .build(),
        );
    }
    writer.steps(steps, &mut trunk_spans, None);
    if let Some(branch) = writer.pending_branch.take() {
        writer.push(TrajectoryEvent {
            timestamp: writer.last_timestamp(),
            branch: Some(branch),
            ..TrajectoryEvent::default()
        });
    }
    if let Some(status) = meta.status {
        writer.patch(
            meta.end_time.unwrap_or_else(|| writer.last_timestamp()),
            TrajectoryPatch::builder()
                .status(status)
                .maybe_error(meta.error)
                .build(),
        );
    }
    step_events.insert(trunk.trajectory_id, trunk_spans);
    Ok(())
}

// Event IDs are local to a trajectory. Only a full document has a global sequence.
struct TrajectoryEvents<'a> {
    events: &'a mut Vec<EventRecord>,
    start: usize,
    session_id: Option<&'a str>,
    trajectory_id: &'a str,
    call_id: Option<&'a str>,
    provider_ids: HashSet<String>,
    pending_branch: Option<EventBranch>,
}

impl<'a> TrajectoryEvents<'a> {
    fn start(
        events: &'a mut Vec<EventRecord>,
        session_id: Option<&'a str>,
        trajectory_id: &'a str,
        call_id: Option<&'a str>,
        timestamp: String,
        header: TrajectoryPatch,
    ) -> Self {
        let mut writer = Self {
            start: events.len(),
            events,
            session_id,
            trajectory_id,
            call_id,
            provider_ids: HashSet::new(),
            pending_branch: None,
        };
        writer.patch(timestamp, header);
        writer
    }

    fn last_timestamp(&self) -> String {
        self.events
            .last()
            .expect("trajectory header")
            .event
            .timestamp
            .clone()
    }

    fn push(&mut self, mut event: TrajectoryEvent) {
        let index = self.events.len() - self.start + 1;
        event.event_id = if let Some(id) = self.call_id {
            format!("{id}#{index}")
        } else {
            event.seq = Some(self.events.len() as u64 + 1);
            format!("ev-{index}")
        };
        self.events.push(
            EventRecord::builder()
                .maybe_session_id(self.session_id.map(str::to_owned))
                .trajectory_id(self.trajectory_id)
                .event(event)
                .build(),
        );
    }

    fn patch(&mut self, timestamp: String, trajectory: TrajectoryPatch) {
        self.push(TrajectoryEvent {
            timestamp,
            trajectory: Some(trajectory),
            ..TrajectoryEvent::default()
        });
    }

    fn steps(
        &mut self,
        steps: impl IntoIterator<Item = Step>,
        spans: &mut Vec<StepEvents>,
        mut metadata: Option<Value>,
    ) {
        for step in steps {
            let span = self.step(step, spans, metadata.take());
            spans.push(span);
        }
    }

    // Each projected step is a complete turn. Reusing a correlation ID would
    // fold it into an earlier step. Keep the provider ID in the step metrics.
    fn turn_id(&mut self, step: &Step) -> Option<String> {
        if step.source != "agent" {
            return None;
        }
        let index = self.events.len() - self.start + 1;
        if let Some(call) = self.call_id {
            // Standalone calls may be appended to the same trajectory.
            return Some(format!("mpx-turn:{call}#{index}"));
        }
        if let Some(id) = step.metrics.as_ref().and_then(|m| m.response_id.as_ref())
            && !id.starts_with("mpx-turn:")
            && self.provider_ids.insert(id.clone())
        {
            return Some(id.clone());
        }
        Some(format!("mpx-turn:{index}"))
    }

    fn step(
        &mut self,
        mut step: Step,
        spans: &[StepEvents],
        metadata: Option<Value>,
    ) -> StepEvents {
        step.step_id = None;
        step.event_ids.clear();
        step.original_trajectory_id = None;
        step.original_trajectory_reason = None;
        if let Some(compaction) = &mut step.compaction {
            let event_at = |step_id: Option<usize>| {
                let index = step_id?.checked_sub(1)?;
                Some(self.events[spans.get(index)?.last].event.event_id.clone())
            };
            compaction.event_id_start = event_at(compaction.step_id_start.take());
            compaction.event_id_end = event_at(compaction.step_id_end.take());
        }

        // Emit tool invocations with the step and send results as separate action updates.
        let mut results = Vec::new();
        for action in &mut step.actions {
            action.event_ids.clear();
            if !action.output.is_empty() || action.errored.is_some() || action.error.is_some() {
                results.push(
                    Action::builder()
                        .action_id(action.action_id.clone())
                        .output(std::mem::take(&mut action.output))
                        .maybe_errored(action.errored.take())
                        .maybe_error(action.error.take())
                        .maybe_end_time(action.end_time.take())
                        .build(),
                );
            }
        }
        let timestamp = step
            .start_time
            .clone()
            .or_else(|| step.end_time.clone())
            .unwrap_or_else(|| self.last_timestamp());
        let action_ts = step.end_time.as_ref().unwrap_or(&timestamp).clone();
        let extensions = metadata.map_or_else(Extensions::new, |metadata| {
            Extensions::new().with_namespace(
                MPX_EVENT_NAMESPACE,
                Map::from_iter([("branch".to_owned(), metadata)]),
            )
        });

        if step.source == "agent" && step.content.is_empty() && step.actions.is_empty() {
            // A recorded empty model turn still has provenance. A bare
            // metrics or stop update would attach to the previous turn.
            step.extensions.insert_namespace(
                MPX_EVENT_NAMESPACE,
                Map::from_iter([("observed_turn".to_owned(), Value::Bool(true))]),
            );
        }

        let first = self.events.len();
        let branch = self.pending_branch.take();
        let response_id = self.turn_id(&step);
        self.push(TrajectoryEvent {
            timestamp,
            branch,
            response_id,
            step: Some(step),
            extensions,
            ..TrajectoryEvent::default()
        });

        for action in results {
            self.push(TrajectoryEvent {
                timestamp: action.end_time.as_ref().unwrap_or(&action_ts).clone(),
                action: Some(action),
                ..TrajectoryEvent::default()
            });
        }
        StepEvents {
            first,
            last: self.events.len() - 1,
        }
    }
}
