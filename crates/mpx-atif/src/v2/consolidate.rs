//! ATIF v2.0 three-phase stream consolidation (`events` to `trajectories`).

use std::collections::{BTreeMap, HashMap, HashSet};

use bon::Builder;
use serde_json::Value;

use crate::Result;

use super::{
    events::ProjectedBranch,
    persistent::{PersistentMap, PersistentSteps},
    project::{
        build_manifest, build_session_record, compute_final_metrics, compute_step_time_bounds,
        derive_trajectory_status, prune_turn_directory, update_earliest, update_latest,
    },
    truncate::{OffloadedBlob, TruncationConfig, apply_truncation},
    wire::{
        Action, AgentMetadata, ApprovalInfo, AtifEventsDocument, AtifTrajectoriesDocument,
        CanonicalAction, CompactionInfo, ContentPart, DocumentMeta, DocumentType,
        EnvironmentDefinition, ErrorInfo, McpServerDefinition, ModelMetadata, OutputContentPart,
        Principal, SCHEMA_VERSION, SandboxInfo, SessionPatch, SkillDefinition, Step, StepMetrics,
        SubagentDefinition, ToolDefinition, Trajectory, TrajectoryEvent, TrajectoryPatch,
        TrajectoryWithSteps, VcsInfo,
    },
};

/// Options controlling `events` -> `trajectories` stream consolidation.
#[derive(Debug, Clone, PartialEq, Eq, Builder)]
pub struct ConsolidateOptions {
    /// Emit in-file off-trunk branches in Delta Mode (`parent_steps_excluded: true`).
    #[builder(default = true)]
    pub delta_mode: bool,
    /// Populate line-1 `meta.manifest` previews.
    #[builder(default = true)]
    pub include_manifest: bool,
    /// Emit `SessionRecord` rows when `session_id` is present on trajectories.
    #[builder(default = true)]
    pub synthesize_sessions: bool,
    /// Phase 3 truncation and optional blob offloading configuration.
    #[builder(default = TruncationConfig::disabled())]
    pub truncation: TruncationConfig,
    /// Optional RFC 3339 `meta.create_time` override.
    #[builder(into)]
    pub create_time: Option<String>,
}

impl Default for ConsolidateOptions {
    fn default() -> Self {
        Self::builder().build()
    }
}

// Establish ownership before any event deduplication. Both files in an
// archive share the trajectory ID space. An omitted session can be supplied
// later, including by another copy of an otherwise identical event.
pub(super) fn trajectory_owners<'a>(
    events: Option<&'a AtifEventsDocument>,
    trajectories: Option<&'a AtifTrajectoriesDocument>,
) -> Result<HashMap<&'a str, &'a str>> {
    let rows = events
        .into_iter()
        .flat_map(|doc| &doc.events)
        .filter_map(|row| Some((row.trajectory_id.as_deref()?, row.session_id.as_deref()?)));
    let entries = trajectories
        .into_iter()
        .flat_map(|doc| &doc.trajectories)
        .filter_map(|entry| Some((entry.trajectory_id.as_str(), entry.session_id.as_deref()?)));
    let targets = events
        .into_iter()
        .flat_map(|doc| &doc.extensions)
        .chain(trajectories.into_iter().flat_map(|doc| &doc.extensions))
        .filter_map(|row| Some((row.trajectory_id.as_deref()?, row.session_id.as_deref()?)));
    let mut owners = HashMap::new();
    for (tid, sid) in entries.chain(rows).chain(targets) {
        if !sid.trim().is_empty() && owners.insert(tid, sid).is_some_and(|owner| owner != sid) {
            return Err(crate::Error::Invalid(format!(
                "conflicting session_id for trajectory {tid}"
            )));
        }
    }
    Ok(owners)
}

impl AtifTrajectoriesDocument {
    // Some IDs, such as retry branches, exist only after projection or consolidation.
    pub(super) fn validate_extension_targets(&self) -> Result<()> {
        if self
            .extensions
            .iter()
            .any(|row| row.trajectory_id.is_some())
        {
            trajectory_owners(None, Some(self))?;
        }
        Ok(())
    }
}

/// Recoverable issue detected during ATIF v2.0 consolidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsolidationFinding {
    /// An event paired a branch jump with a metadata or action payload.
    BranchIgnored,
    /// A later event reused an event ID in the same scope.
    DuplicateEventId,
    /// An event had an invalid payload or routing envelope and was skipped.
    InvalidEventPayload,
    /// A consolidated action lacks a required name.
    MissingActionName,
    /// A consolidated trajectory lacks a required agent name.
    MissingAgentName,
    /// A branch references an unknown or ineligible event.
    UnknownBranchTarget,
}

impl ConsolidationFinding {
    /// Upstream ATIF conformance rule identifier.
    #[must_use]
    pub const fn rule(self) -> &'static str {
        match self {
            Self::BranchIgnored => "consolidation-branch-ignored",
            Self::DuplicateEventId => "consolidation-duplicate-event-id",
            Self::InvalidEventPayload => "consolidation-invalid-event-payload",
            Self::MissingActionName => "consolidation-missing-action-name",
            Self::MissingAgentName => "consolidation-missing-agent-name",
            Self::UnknownBranchTarget => "consolidation-unknown-branch-target",
        }
    }
}

/// Consolidates an ATIF v2.0 events document into an in-memory trajectory snapshot.
///
/// Incomplete streams can produce snapshots before supplying all required names.
///
/// # Errors
/// Returns an error for cycles or conflicting trajectory ownership.
pub fn consolidate_events(
    events_doc: &AtifEventsDocument,
    options: &ConsolidateOptions,
) -> Result<(AtifTrajectoriesDocument, Vec<OffloadedBlob>)> {
    consolidate_events_with_findings(events_doc, options, |_| {})
}

/// Consolidates events and reports recoverable findings with their event or
/// trajectory identifier.
///
/// # Errors
/// Returns an error for cycles, conflicting trajectory ownership, or an opaque
/// future-minor event stream.
#[expect(
    clippy::too_many_lines,
    reason = "event consolidation coordinates ordering, lineage, and trajectory assembly"
)]
pub fn consolidate_events_with_findings(
    events_doc: &AtifEventsDocument,
    options: &ConsolidateOptions,
    mut report: impl FnMut((ConsolidationFinding, &str)),
) -> Result<(AtifTrajectoriesDocument, Vec<OffloadedBlob>)> {
    if events_doc.future_rows.is_some() {
        return Err(crate::Error::Invalid(
            "cannot consolidate opaque future-minor events".into(),
        ));
    }
    let owners = trajectory_owners(Some(events_doc), None)?;
    let mut seen_session_events = HashSet::new();
    let mut seen_traj_events = HashSet::new();
    let mut session_patches: BTreeMap<String, SessionPatch> = BTreeMap::new();
    let mut traj_states: Vec<(String, TrajectoryStreamState)> = Vec::new();
    let mut traj_idx_by_id: HashMap<String, usize> = HashMap::new();

    // Phase 1: Ingest & DAG linearization per trajectory_id.
    for rec in &events_doc.events {
        let ev = &rec.event;

        let payload_count = [
            ev.session.is_some(),
            ev.trajectory.is_some(),
            ev.step.is_some(),
            ev.action.is_some(),
        ]
        .into_iter()
        .filter(|present| *present)
        .count();
        let session_event = ev.session.is_some();
        let scope = if session_event && rec.trajectory_id.is_none() {
            rec.session_id.as_ref()
        } else if session_event {
            None
        } else {
            rec.trajectory_id.as_ref()
        };
        let Some(scope) = scope.filter(|id| !id.is_empty()) else {
            report((ConsolidationFinding::InvalidEventPayload, &ev.event_id));
            continue;
        };
        if payload_count > 1 || (payload_count == 0 && ev.branch.is_none()) {
            report((ConsolidationFinding::InvalidEventPayload, &ev.event_id));
            continue;
        }
        if ev.branch.is_some() && (session_event || ev.trajectory.is_some() || ev.action.is_some())
        {
            report((ConsolidationFinding::BranchIgnored, &ev.event_id));
        }

        if let Some(sp) = &ev.session {
            if seen_session_events.insert((scope, &ev.event_id)) {
                let entry = session_patches.entry(scope.clone()).or_default();
                merge_session_patch(entry, sp);
            } else {
                report((ConsolidationFinding::DuplicateEventId, &ev.event_id));
            }
            continue;
        }

        let tid = scope;
        if !seen_traj_events.insert((tid, &ev.event_id)) {
            report((ConsolidationFinding::DuplicateEventId, &ev.event_id));
            continue;
        }
        let idx = if let Some(&idx) = traj_idx_by_id.get(tid) {
            idx
        } else {
            let idx = traj_states.len();
            traj_idx_by_id.insert(tid.clone(), idx);
            traj_states.push((
                tid.clone(),
                TrajectoryStreamState::new(owners.get(tid.as_str()).copied().map(str::to_owned)),
            ));
            idx
        };

        let state = &mut traj_states[idx].1;
        if ev.action.is_none()
            && ev.trajectory.is_none()
            && let Some(target) = ev
                .branch
                .as_ref()
                .and_then(|branch| branch.after_event_id.as_ref())
            && !state.events.contains_key(target)
            && !state.branch_aliases.contains_key(target)
        {
            report((ConsolidationFinding::UnknownBranchTarget, &ev.event_id));
        }
        state.ingest_event(ev);
    }

    // Collect all trajectory IDs so extracted branch IDs never collide.
    let mut used_ids: HashSet<String> = traj_states.iter().map(|(id, _)| id.clone()).collect();
    let mut all_trajectories: Vec<TrajectoryWithSteps> = Vec::new();
    let mut moved_event_owner: HashMap<(String, String), String> = HashMap::new();
    let mut moved_action_owner: HashMap<(String, String), String> = HashMap::new();
    let mut trajectory_updates: Vec<Option<std::sync::Arc<StepUpdate>>> = Vec::new();
    let mut trajectory_event_indices: Vec<PersistentMap<String, usize>> = Vec::new();
    let mut trajectory_action_indices: Vec<PersistentMap<String, (usize, usize)>> = Vec::new();
    let mut trajectory_ids: Vec<String> = Vec::new();
    let mut pre_step_events: HashMap<String, HashSet<String>> = HashMap::new();
    let mut branch_counters: HashMap<(String, String), usize> = HashMap::new();

    for (tid, state) in &traj_states {
        pre_step_events.insert(tid.clone(), state.pre_step_trajectory_events.clone());

        // Winning trunk event chain.
        let trunk_chain = state.extract_chain(state.head.as_deref(), None);
        let extracted_branches = state.extract_branches(&trunk_chain);
        let needed_fork_targets: HashSet<&str> = extracted_branches
            .iter()
            .filter_map(|branch| branch.fork_event_id.as_deref())
            .collect();
        let trunk_idx = all_trajectories.len();
        let mut trunk_machine = TurnMachine::new(trunk_idx);
        // Only fork points that actually feed a branch need a resumable snapshot.
        let mut node_snapshots = HashMap::new();

        for eid in &trunk_chain {
            if let Some(ev) = state.events.get(eid) {
                trunk_machine.fold(ev);
                if needed_fork_targets.contains(eid.as_str()) {
                    node_snapshots.insert(eid.clone(), (trunk_idx, trunk_machine.clone()));
                }
            }
        }
        let mut trunk_steps = materialize_range(&trunk_machine.steps, 0);
        populate_discriminators(&mut trunk_steps);

        let trunk_traj = build_trajectory_from_patch(
            &state.base_patch,
            Some(&state.trunk_patch),
            &trunk_steps,
            &state.event_timestamps,
        );
        all_trajectories.push(
            TrajectoryWithSteps::builder()
                .maybe_session_id(state.session_id.clone())
                .trajectory_id(tid.clone())
                .trajectory(trunk_traj)
                .steps(trunk_steps)
                .build(),
        );
        trajectory_updates.push(trunk_machine.updates.clone());
        trajectory_event_indices.push(trunk_machine.events_by_id.clone());
        trajectory_action_indices.push(trunk_machine.actions_by_id.clone());
        trajectory_ids.push(tid.clone());

        for branch in &extracted_branches {
            let fork_event_id = branch.fork_event_id.clone();
            let branch_events = &branch.branch_events;
            let branch_idx = all_trajectories.len();

            // Clone Phase 2 machine state at E_fork (on trunk or an earlier branch), or fresh at root.
            let (
                parent_tid,
                parent_traj_idx,
                mut branch_machine,
                prefix_step_count,
                origin_updates,
            ) = if let Some(ref fork_id) = fork_event_id
                && let Some((owner_idx, snap)) = node_snapshots.get(fork_id)
            {
                let owner_tid = &all_trajectories[*owner_idx].trajectory_id;
                let mut cloned = snap.clone();
                let prefix_count = cloned.steps.len();
                let origin_updates = cloned.updates.clone();
                cloned.owner = branch_idx;
                (
                    owner_tid.clone(),
                    *owner_idx,
                    cloned,
                    prefix_count,
                    origin_updates,
                )
            } else {
                (
                    tid.clone(),
                    trunk_idx,
                    TurnMachine::new(branch_idx),
                    0,
                    None,
                )
            };

            let mut branch_timestamps: Vec<String> = Vec::new();
            for eid in branch_events {
                if let Some(ev) = state.events.get(eid) {
                    if !ev.timestamp.is_empty() {
                        branch_timestamps.push(ev.timestamp.clone());
                    }
                    branch_machine.fold(ev);
                    if needed_fork_targets.contains(eid.as_str()) {
                        node_snapshots.insert(eid.clone(), (branch_idx, branch_machine.clone()));
                    }
                }
            }

            // Determine parent_reason: explicit or "retry" (single replaced agent step) vs "rewind".
            let diverged_start = prefix_step_count.min(branch_machine.steps.len());
            let reason = branch.reason.clone().unwrap_or_else(|| {
                if branch_machine.steps.len() - diverged_start == 1
                    && branch_machine
                        .steps
                        .get(diverged_start)
                        .is_some_and(|step| step.source == "agent")
                {
                    "retry".to_owned()
                } else {
                    "rewind".to_owned()
                }
            });

            // Projection orders branches by recency, but emits them in fork
            // order. Preserve their original IDs when crossing that boundary.
            let metadata = state
                .events
                .get(&branch_events[0])
                .and_then(ProjectedBranch::from_event);
            let branch_tid = if let Some(meta) = &metadata
                && !meta.trajectory_id.is_empty()
                && used_ids.insert(meta.trajectory_id.clone())
            {
                meta.trajectory_id.clone()
            } else {
                let counter = branch_counters
                    .entry((parent_tid.clone(), reason.clone()))
                    .or_insert(0);
                loop {
                    *counter += 1;
                    let id = format!("{parent_tid}#{reason}-{counter}");
                    if used_ids.insert(id.clone()) {
                        break id;
                    }
                }
            };
            pre_step_events.insert(branch_tid.clone(), state.pre_step_trajectory_events.clone());
            // Apply Delta Mode if enabled and pre-fork steps exist.
            let unchanged_prefix = if options.delta_mode && prefix_step_count > 0 {
                // Keep from first diverged step (comparing against parent's finalized steps).
                let parent_steps = &all_trajectories[parent_traj_idx].steps;
                let parent_offset = all_trajectories[parent_traj_idx]
                    .trajectory
                    .first_step_id
                    .unwrap_or(1)
                    .saturating_sub(1);
                let mut updated_indices = Vec::new();
                collect_update_indices(
                    trajectory_updates[parent_traj_idx].as_ref(),
                    origin_updates.as_ref(),
                    &mut updated_indices,
                );
                collect_update_indices(
                    branch_machine.updates.as_ref(),
                    origin_updates.as_ref(),
                    &mut updated_indices,
                );
                unchanged_delta_prefix(
                    &branch_machine.steps,
                    prefix_step_count,
                    parent_steps,
                    parent_offset,
                    updated_indices,
                )
            } else {
                0
            };
            let parent_steps_excluded =
                (prefix_step_count > 0).then_some(options.delta_mode && unchanged_prefix > 0);
            let emit_start = if parent_steps_excluded == Some(true) {
                unchanged_prefix
            } else {
                0
            };
            let mut branch_steps = materialize_range(&branch_machine.steps, emit_start);
            for (offset, step) in branch_steps.iter_mut().enumerate() {
                let idx = emit_start + offset;
                if idx < prefix_step_count {
                    if let Some(record) = branch_machine.steps.get_record(idx)
                        && step.original_trajectory_id.is_none()
                    {
                        step.original_trajectory_id = Some(
                            trajectory_ids
                                .get(record.owner)
                                .cloned()
                                .unwrap_or_else(|| parent_tid.clone()),
                        );
                    }
                    if step.original_trajectory_id.is_some() {
                        step.original_trajectory_reason = Some(reason.clone());
                    }
                }
            }
            populate_discriminators(&mut branch_steps);

            let parent_step_id = fork_event_id.as_ref().and_then(|feid| {
                trajectory_event_indices[parent_traj_idx]
                    .get(feid)
                    .copied()
                    .or_else(|| (prefix_step_count > 0).then_some(prefix_step_count))
            });

            for eid in branch_events {
                moved_event_owner.insert((tid.clone(), eid.clone()), branch_tid.clone());
            }
            for step in &branch_steps {
                for action in &step.actions {
                    moved_action_owner
                        .insert((tid.clone(), action.action_id.clone()), branch_tid.clone());
                }
            }

            let mut branch_traj = build_trajectory_from_patch(
                &state.base_patch,
                None,
                &branch_steps,
                &branch_timestamps,
            );
            branch_traj.parent_trajectory_id = Some(parent_tid);
            branch_traj.parent_reason = Some(reason);
            branch_traj.parent_event_id = fork_event_id;
            branch_traj.parent_step_id = parent_step_id;
            branch_traj.parent_steps_excluded = parent_steps_excluded;

            let mut branch = TrajectoryWithSteps::builder()
                .maybe_session_id(state.session_id.clone())
                .trajectory_id(branch_tid.clone())
                .trajectory(branch_traj)
                .steps(branch_steps)
                .build();
            if let Some(meta) = metadata {
                branch.trajectory.title = meta.title;
                if meta.agent.is_some() {
                    branch.trajectory.agent = meta.agent;
                }
                branch.trajectory.extensions = meta.extensions;
                if parent_steps_excluded == Some(true) {
                    prune_turn_directory(&mut branch);
                }
            }
            all_trajectories.push(branch);
            trajectory_updates.push(branch_machine.updates.clone());
            trajectory_event_indices.push(branch_machine.events_by_id.clone());
            trajectory_action_indices.push(branch_machine.actions_by_id.clone());
            trajectory_ids.push(branch_tid);
        }
    }

    // Phase 3: Resolve transitive lineage, parent_step_id, compaction ranges, and rollups.
    resolve_lineage_and_compaction(
        &mut all_trajectories,
        &trajectory_ids,
        &trajectory_event_indices,
        &trajectory_action_indices,
        &moved_event_owner,
        &moved_action_owner,
        &pre_step_events,
    )?;

    // Build SessionRecords when requested or when session patches appeared.
    let mut session_ids: Vec<String> = Vec::new();
    let mut seen_sids: HashSet<String> = HashSet::new();
    for sid in session_patches.keys() {
        if seen_sids.insert(sid.clone()) {
            session_ids.push(sid.clone());
        }
    }
    if options.synthesize_sessions {
        for tws in &all_trajectories {
            if let Some(sid) = &tws.session_id
                && seen_sids.insert(sid.clone())
            {
                session_ids.push(sid.clone());
            }
        }
    }

    let mut sessions = Vec::with_capacity(session_ids.len());
    for sid in session_ids {
        let mut rec = build_session_record(&sid, all_trajectories.iter().map(|tws| (tws, &[][..])));
        if let Some(patch) = session_patches.get(&sid) {
            if patch.title.is_some() {
                rec.session.title.clone_from(&patch.title);
            }
            if patch.principal.is_some() {
                rec.session.principal.clone_from(&patch.principal);
            }
            if let Some(tags) = &patch.tags {
                rec.session.tags.clone_from(tags);
            }
            if patch.final_metrics.is_some() {
                rec.session.final_metrics.clone_from(&patch.final_metrics);
            }
            rec.session.extensions.merge_from(&patch.extensions);
        }
        sessions.push(rec);
    }

    let mut doc = AtifTrajectoriesDocument::builder()
        .meta(
            DocumentMeta::builder()
                .schema_version(SCHEMA_VERSION)
                .document_type(DocumentType::Trajectories)
                .maybe_create_time(
                    options
                        .create_time
                        .clone()
                        .or_else(|| events_doc.meta.create_time.clone()),
                )
                .build(),
        )
        .sessions(sessions)
        .trajectories(all_trajectories)
        .extensions(events_doc.extensions.clone())
        .build();

    for entry in &doc.trajectories {
        if entry
            .trajectory
            .agent
            .as_ref()
            .and_then(|agent| agent.name.as_deref())
            .is_none_or(str::is_empty)
        {
            report((ConsolidationFinding::MissingAgentName, &entry.trajectory_id));
        }
        for action in entry.steps.iter().flat_map(|step| &step.actions) {
            if action.name.as_deref().is_none_or(str::is_empty) {
                report((ConsolidationFinding::MissingActionName, &action.action_id));
            }
        }
    }

    doc.validate_extension_targets()?;
    let blobs = apply_truncation(&mut doc, &options.truncation);
    if options.include_manifest {
        doc.meta.manifest = Some(build_manifest(&doc.sessions, &doc.trajectories));
    }

    Ok((doc, blobs))
}

struct TrajectoryStreamState {
    session_id: Option<String>,
    base_patch: TrajectoryPatch,
    trunk_patch: TrajectoryPatch,
    events: HashMap<String, TrajectoryEvent>,
    prev: HashMap<String, Option<String>>,
    head: Option<String>,
    displaced_tips: Vec<(String, Option<String>)>,
    branch_aliases: HashMap<String, Option<String>>,
    action_declarations: HashMap<String, Vec<String>>,
    pre_step_trajectory_events: HashSet<String>,
    seen_execution_event: bool,
    event_timestamps: Vec<String>,
}

impl TrajectoryStreamState {
    fn new(session_id: Option<String>) -> Self {
        Self {
            session_id,
            base_patch: TrajectoryPatch::default(),
            trunk_patch: TrajectoryPatch::default(),
            events: HashMap::new(),
            prev: HashMap::new(),
            head: None,
            displaced_tips: Vec::new(),
            branch_aliases: HashMap::new(),
            action_declarations: HashMap::new(),
            pre_step_trajectory_events: HashSet::new(),
            seen_execution_event: false,
            event_timestamps: Vec::new(),
        }
    }

    fn ingest_event(&mut self, ev: &TrajectoryEvent) {
        if !ev.timestamp.is_empty() {
            self.event_timestamps.push(ev.timestamp.clone());
        }

        // Off-`prev` `{ trajectory }` patch.
        if let Some(patch) = &ev.trajectory {
            merge_trajectory_base_patch(&mut self.base_patch, patch);
            merge_trajectory_trunk_patch(&mut self.trunk_patch, patch);
            if !self.seen_execution_event {
                self.pre_step_trajectory_events.insert(ev.event_id.clone());
            }
            return;
        }

        // Action event (branch ignored if present).
        if let Some(action) = &ev.action {
            self.seen_execution_event = true;
            self.events.insert(ev.event_id.clone(), ev.clone());
            // Alternate results for the same invocation can redeclare its ID
            // on a sibling branch. Prefer a declaration on the current chain.
            if let Some(declarations) = self.action_declarations.get(&action.action_id)
                && !declarations
                    .iter()
                    .rev()
                    .any(|id| self.is_on_active_chain(id))
                && let Some(decl_id) = declarations.last()
            {
                // Attach to displaced branch owning `decl_id` without moving trunk head.
                if let Some(tip_idx) = self
                    .displaced_tips
                    .iter()
                    .position(|(tip, _)| self.is_ancestor_of(decl_id, tip))
                {
                    let old_tip = self.displaced_tips[tip_idx].0.clone();
                    self.prev.insert(ev.event_id.clone(), Some(old_tip));
                    self.displaced_tips[tip_idx].0.clone_from(&ev.event_id);
                    return;
                }
            }
            self.prev.insert(ev.event_id.clone(), self.head.clone());
            self.head = Some(ev.event_id.clone());
            self.action_declarations
                .entry(action.action_id.clone())
                .or_insert_with(|| vec![ev.event_id.clone()]);
            return;
        }

        // Branch jump (standalone or paired with `step`).
        if let Some(branch) = &ev.branch {
            let resolved_target = match &branch.after_event_id {
                None => Some(None),
                Some(target_id) => {
                    if let Some(alias) = self.branch_aliases.get(target_id) {
                        Some(alias.clone())
                    } else if self.events.contains_key(target_id) {
                        Some(Some(target_id.clone()))
                    } else {
                        // Unknown or `{ trajectory }` target: warn and fall back to linear chaining.
                        None
                    }
                }
            };

            if let Some(target) = resolved_target {
                if let Some(cur_head) = &self.head
                    && self.head != target
                {
                    self.displaced_tips
                        .push((cur_head.clone(), branch.reason.clone()));
                }
                self.head = target;
            }

            if ev.step.is_none() {
                // Standalone branch aliases its event_id to the new head.
                self.branch_aliases
                    .insert(ev.event_id.clone(), self.head.clone());
                return;
            }
        }

        // Step event (linear or following branch jump above).
        if let Some(step) = &ev.step {
            self.seen_execution_event = true;
            self.events.insert(ev.event_id.clone(), ev.clone());
            self.prev.insert(ev.event_id.clone(), self.head.clone());
            self.head = Some(ev.event_id.clone());
            for action in &step.actions {
                self.action_declarations
                    .entry(action.action_id.clone())
                    .or_default()
                    .push(ev.event_id.clone());
            }
        }
    }

    fn is_on_active_chain(&self, target_id: &str) -> bool {
        let Some(head) = self.head.as_deref() else {
            return false;
        };
        self.is_ancestor_of(target_id, head)
    }

    fn is_ancestor_of(&self, ancestor_id: &str, start_id: &str) -> bool {
        let mut cursor = Some(start_id);
        let mut guard = 0;
        while let Some(cur) = cursor {
            if cur == ancestor_id {
                return true;
            }
            guard += 1;
            if guard > self.prev.len() + 1 {
                break;
            }
            cursor = self.prev.get(cur).and_then(Option::as_deref);
        }
        false
    }

    fn extract_chain(&self, tip: Option<&str>, stop_at: Option<&HashSet<String>>) -> Vec<String> {
        let mut chain = Vec::new();
        let mut cursor = tip;
        let mut guard = 0;
        while let Some(cur) = cursor {
            if stop_at.is_some_and(|s| s.contains(cur)) {
                break;
            }
            chain.push(cur.to_owned());
            guard += 1;
            if guard > self.prev.len() + 1 {
                break;
            }
            cursor = self.prev.get(cur).and_then(Option::as_deref);
        }
        chain.reverse();
        chain
    }

    fn extract_branch_to_ancestor(
        &self,
        leaf_id: &str,
        visited: &HashSet<String>,
    ) -> (Option<String>, Vec<String>) {
        let mut branch_events = Vec::new();
        let mut cursor = Some(leaf_id);
        let mut fork_ancestor = None;
        let mut guard = 0;
        while let Some(cur) = cursor {
            if visited.contains(cur) {
                fork_ancestor = Some(cur.to_owned());
                break;
            }
            branch_events.push(cur.to_owned());
            guard += 1;
            if guard > self.prev.len() + 1 {
                break;
            }
            cursor = self.prev.get(cur).and_then(Option::as_deref);
        }
        branch_events.reverse();
        (fork_ancestor, branch_events)
    }

    fn extract_branches(&self, trunk_chain: &[String]) -> Vec<ExtractedBranch> {
        let mut visited_nodes: HashSet<String> = trunk_chain.iter().cloned().collect();
        let mut branches = Vec::new();
        for (leaf_id, reason) in &self.displaced_tips {
            if visited_nodes.contains(leaf_id) {
                continue;
            }
            let (fork_event_id, branch_events) =
                self.extract_branch_to_ancestor(leaf_id, &visited_nodes);
            if branch_events.is_empty() {
                continue;
            }
            for event_id in &branch_events {
                visited_nodes.insert(event_id.clone());
            }
            branches.push(ExtractedBranch {
                fork_event_id,
                branch_events,
                reason: reason.clone(),
            });
        }
        branches
    }
}

struct ExtractedBranch {
    fork_event_id: Option<String>,
    branch_events: Vec<String>,
    reason: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnState {
    Idle,
    Generating,
    Observed,
}

#[derive(Debug)]
struct StepUpdate {
    index: usize,
    previous: Option<std::sync::Arc<Self>>,
}

#[derive(Debug, Clone)]
struct TurnMachine {
    owner: usize,
    state: TurnState,
    steps: PersistentSteps,
    updates: Option<std::sync::Arc<StepUpdate>>,
    current_step: Option<usize>,
    events_by_id: PersistentMap<String, usize>,
    step_events_by_id: PersistentMap<String, usize>,
    actions_by_id: PersistentMap<String, (usize, usize)>,
    steps_by_response_id: PersistentMap<String, usize>,
    response_ids_by_step: PersistentMap<usize, String>,
}

impl TurnMachine {
    fn new(owner: usize) -> Self {
        Self {
            owner,
            state: TurnState::Idle,
            steps: PersistentSteps::default(),
            updates: None,
            current_step: None,
            events_by_id: PersistentMap::default(),
            step_events_by_id: PersistentMap::default(),
            actions_by_id: PersistentMap::default(),
            steps_by_response_id: PersistentMap::default(),
            response_ids_by_step: PersistentMap::default(),
        }
    }

    fn push_step(&mut self, mut step: Step, ev: &TrajectoryEvent) {
        if step.event_ids.is_empty() {
            step.event_ids.push(ev.event_id.clone());
        }
        let index = self.steps.len();
        for (i, action) in step.actions.iter_mut().enumerate() {
            if action.event_ids.is_empty() {
                action.event_ids.push(ev.event_id.clone());
            }
            self.actions_by_id
                .insert(action.action_id.clone(), (index, i));
        }
        if step.source == "agent" {
            self.current_step = Some(index);
            self.state = TurnState::Generating;
            if let Some(id) = &ev.response_id {
                self.steps_by_response_id.insert(id.clone(), index);
                self.response_ids_by_step.insert(index, id.clone());
            }
        } else {
            self.current_step = None;
            self.state = TurnState::Idle;
        }
        self.steps.push(step, self.owner);
        self.index_step_events(index);
    }

    fn update_step(&mut self, index: usize, edit: impl FnOnce(&mut Step)) {
        self.updates = Some(std::sync::Arc::new(StepUpdate {
            index,
            previous: self.updates.take(),
        }));
        self.steps.update_step(index, edit);
    }

    fn index_step_events(&mut self, index: usize) {
        let step_id = index + 1;
        let step = self.steps.get(index).expect("indexed step exists");
        for event_id in &step.event_ids {
            self.events_by_id.insert(event_id.clone(), step_id);
            self.step_events_by_id.insert(event_id.clone(), index);
        }
        for action in &step.actions {
            for event_id in &action.event_ids {
                self.events_by_id.insert(event_id.clone(), step_id);
            }
        }
    }

    /// Records an event against the highest step that owns it, matching the
    /// final ascending step-order scan used when trajectories are materialized.
    fn record_event(&mut self, event_id: &str, index: usize) {
        let step_id = index + 1;
        if self
            .events_by_id
            .get(event_id)
            .is_none_or(|&existing| existing < step_id)
        {
            self.events_by_id.insert(event_id.to_owned(), step_id);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "event folding keeps all state-machine transitions in one match"
    )]
    fn fold(&mut self, ev: &TrajectoryEvent) {
        // R2: `{ action }` for existing `action_id`.
        if let Some(incoming_action) = &ev.action
            && let Some(&(step_idx, act_idx)) = self.actions_by_id.get(&incoming_action.action_id)
        {
            self.update_step(step_idx, |step| {
                let action = &mut step.actions[act_idx];
                merge_action_in_place(action, incoming_action, &ev.event_id, &ev.timestamp);
                if (incoming_action.end_time.is_some() || !incoming_action.output.is_empty())
                    && let Some(act_end) = &action.end_time
                {
                    advance_end_time(&mut step.end_time, act_end);
                }
            });
            self.record_event(&ev.event_id, step_idx);
            if self.current_step == Some(step_idx) {
                self.state = TurnState::Observed;
            }
            return;
        }

        // R3/R4: `{ step }` (`user` | `system`).
        if let Some(incoming_step) = &ev.step
            && matches!(incoming_step.source.as_str(), "user" | "system")
        {
            self.current_step = None;
            // Coalesce a `system` compaction boundary step with an immediately following
            // summary-only compaction event (R3/R4).
            let last_step = self.steps.len().checked_sub(1);
            let can_coalesce = incoming_step.source == "system"
                && is_summary_only_compaction(incoming_step)
                && last_step.is_some_and(|index| {
                    self.steps.get(index).is_some_and(|prev| {
                        prev.source == "system"
                            && prev
                                .compaction
                                .as_ref()
                                .is_some_and(|compaction| compaction.summary.is_none())
                    })
                });
            if let Some(prev_idx) = last_step.filter(|_| can_coalesce) {
                let already_recorded = self
                    .step_events_by_id
                    .get(&ev.event_id)
                    .is_some_and(|&index| index == prev_idx);
                self.update_step(prev_idx, |prev| {
                    if !already_recorded {
                        prev.event_ids.push(ev.event_id.clone());
                    }
                    if let Some(et) = incoming_step
                        .end_time
                        .as_deref()
                        .or_else(|| (!ev.timestamp.is_empty()).then_some(ev.timestamp.as_str()))
                    {
                        advance_end_time(&mut prev.end_time, et);
                    }
                    if let (Some(dst_comp), Some(inc_comp)) =
                        (prev.compaction.as_mut(), incoming_step.compaction.as_ref())
                    {
                        merge_compaction_info(dst_comp, inc_comp);
                    }
                    for part in &incoming_step.content {
                        append_content_part(&mut prev.content, part.clone());
                    }
                    if let Some(m) = &incoming_step.metrics {
                        merge_step_metrics_snapshot(
                            prev.metrics.get_or_insert_with(StepMetrics::default),
                            m,
                        );
                    }
                    prev.modified_fields.extend(
                        incoming_step
                            .modified_fields
                            .iter()
                            .map(|(k, v)| (k.clone(), v.clone())),
                    );
                    prev.extensions.merge_from(&incoming_step.extensions);
                });
                if !already_recorded {
                    self.step_events_by_id.insert(ev.event_id.clone(), prev_idx);
                }
                self.record_event(&ev.event_id, prev_idx);
                self.state = TurnState::Idle;
                return;
            }

            let mut step = incoming_step.clone();
            if step.start_time.is_none() && !ev.timestamp.is_empty() {
                step.start_time = Some(ev.timestamp.clone());
            }
            if step.end_time.is_none() && !ev.timestamp.is_empty() {
                step.end_time = Some(ev.timestamp.clone());
            }
            self.push_step(step, ev);
            return;
        }

        // R5: `response_id` matches existing step $S_k$.
        if let Some(resp_id) = &ev.response_id
            && let Some(&step_idx) = self.steps_by_response_id.get(resp_id)
        {
            self.merge_into_step(step_idx, ev);
            return;
        }

        // R9: A late metrics/stop update can introduce another ID for the same turn.
        if let Some(incoming_step) = &ev.step
            && is_metrics_or_stop_only(incoming_step)
        {
            let target = self
                .current_step
                .or_else(|| self.steps.rposition(|s| s.source == "agent"));
            if let Some(step_idx) = target {
                self.merge_into_step(step_idx, ev);
            }
            return;
        }

        // R7: In GENERATING, coalesce if response_id matches or (response_id unset && S.stop_reason unset).
        if self.state == TurnState::Generating
            && let Some(step_idx) = self.current_step
        {
            let current = self.steps.get(step_idx).expect("current step exists");
            // R5 already matched all explicit correlation IDs. Only fall back to
            // the provider ID in metrics for a turn with no correlation ID.
            let resp_matches = ev.response_id.is_some()
                && self.response_ids_by_step.get(&step_idx).is_none()
                && current
                    .metrics
                    .as_ref()
                    .and_then(|m| m.response_id.as_ref())
                    == ev.response_id.as_ref();
            let unkeyed_open = ev.response_id.is_none() && current.stop_reason.is_none();
            if resp_matches || unkeyed_open {
                self.merge_into_step(step_idx, ev);
                return;
            }
        }

        // R6/R8/R10: Open a new agent step $S'$.
        let step_idx = self.steps.len();
        let new_step = Step::builder().source("agent").build();
        self.steps.push(new_step, self.owner);
        self.current_step = Some(step_idx);
        self.merge_into_step(step_idx, ev);
        self.state = TurnState::Generating;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "merging incremental events into a step keeps field precedence rules adjacent"
    )]
    fn merge_into_step(&mut self, step_idx: usize, ev: &TrajectoryEvent) {
        if let Some(inc) = &ev.step {
            for action in &inc.actions {
                if let Some(&(owner_step_idx, act_idx)) = self.actions_by_id.get(&action.action_id)
                {
                    self.update_step(owner_step_idx, |step| {
                        merge_action_in_place(
                            &mut step.actions[act_idx],
                            action,
                            &ev.event_id,
                            &ev.timestamp,
                        );
                    });
                    self.record_event(&ev.event_id, owner_step_idx);
                } else {
                    let mut cloned = action.clone();
                    if cloned.event_ids.is_empty() {
                        cloned.event_ids.push(ev.event_id.clone());
                    }
                    let act_idx = self
                        .steps
                        .get(step_idx)
                        .expect("target step exists")
                        .actions
                        .len();
                    let action_id = cloned.action_id.clone();
                    let action_event_ids = cloned.event_ids.clone();
                    self.update_step(step_idx, |step| step.actions.push(cloned));
                    self.actions_by_id.insert(action_id, (step_idx, act_idx));
                    for event_id in action_event_ids {
                        self.record_event(&event_id, step_idx);
                    }
                }
            }
        }

        let appended_action = ev.action.as_ref().map(|action| {
            let mut cloned = Action::builder()
                .action_id(action.action_id.clone())
                .build();
            merge_action_in_place(&mut cloned, action, &ev.event_id, &ev.timestamp);
            cloned
        });
        let appended_action_id = appended_action
            .as_ref()
            .map(|action| action.action_id.clone());
        let mut appended_action_index = None;
        let response_id = ev
            .response_id
            .clone()
            .or_else(|| self.response_ids_by_step.get(&step_idx).cloned());
        let already_in_step = self
            .step_events_by_id
            .get(&ev.event_id)
            .is_some_and(|&index| index == step_idx);
        let step_events_empty = self
            .steps
            .get(step_idx)
            .is_some_and(|step| step.event_ids.is_empty());
        let add_step_event =
            (!already_in_step && ev.step.is_some()) || (step_events_empty && ev.action.is_some());

        self.update_step(step_idx, |step| {
            if add_step_event {
                step.event_ids.push(ev.event_id.clone());
            }

            if let Some(inc) = &ev.step {
                if let Some(st) = &inc.start_time
                    && step.start_time.is_none()
                {
                    step.start_time = Some(st.clone());
                }
                if let Some(et) = &inc.end_time {
                    advance_end_time(&mut step.end_time, et);
                }
            }
            if !ev.timestamp.is_empty() {
                if step.start_time.is_none() {
                    step.start_time = Some(ev.timestamp.clone());
                }
                advance_end_time(&mut step.end_time, &ev.timestamp);
            }

            if let Some(inc) = &ev.step {
                merge_optional(
                    &mut step.original_trajectory_id,
                    inc.original_trajectory_id.as_ref(),
                );
                merge_optional(
                    &mut step.original_trajectory_reason,
                    inc.original_trajectory_reason.as_ref(),
                );
                merge_optional(&mut step.agent_name, inc.agent_name.as_ref());
                if let Some(m) = &inc.model {
                    merge_model_metadata(step.model.get_or_insert_with(ModelMetadata::default), m);
                }
                if let Some(comp) = &inc.compaction {
                    match step.compaction.as_mut() {
                        Some(dst) => merge_compaction_info(dst, comp),
                        None => step.compaction = Some(comp.clone()),
                    }
                }
                for part in &inc.content {
                    append_content_part(&mut step.content, part.clone());
                }
                step.citations.extend(inc.citations.iter().cloned());
                if let Some(err) = &inc.error {
                    merge_error_info(step.error.get_or_insert_with(Default::default), err);
                }
                if inc.stop_reason.is_some() {
                    step.stop_reason.clone_from(&inc.stop_reason);
                }
                if let Some(metrics) = &inc.metrics {
                    let target = step.metrics.get_or_insert_with(StepMetrics::default);
                    merge_step_metrics_snapshot(target, metrics);
                }
                step.modified_fields.extend(
                    inc.modified_fields
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone())),
                );
                step.extensions.merge_from(&inc.extensions);
            }

            if let Some(action) = appended_action {
                let act_idx = step.actions.len();
                let aid = action.action_id.clone();
                if let Some(end_time) = &action.end_time {
                    advance_end_time(&mut step.end_time, end_time);
                }
                step.actions.push(action);
                let has_marker = step
                    .content
                    .iter()
                    .any(|part| part.action_id.as_deref() == Some(aid.as_str()));
                if !has_marker {
                    step.content.push(ContentPart::action(aid));
                }
                appended_action_index = Some(act_idx);
            }

            // Propagate `ev.response_id` onto `Step.metrics.response_id` ONLY when `Step.metrics`
            // is already present and `metrics.response_id` is unset.
            if let Some(resp_id) = &response_id
                && let Some(metrics) = step.metrics.as_mut()
                && metrics.response_id.is_none()
            {
                metrics.response_id = Some(resp_id.clone());
            }
        });
        if add_step_event {
            self.step_events_by_id.insert(ev.event_id.clone(), step_idx);
        }

        if let Some(action_id) = appended_action_id {
            let act_idx = appended_action_index.expect("appended action index");
            let step = self.steps.get(step_idx).expect("target step exists");
            let action_event_ids = step.actions[act_idx].event_ids.clone();
            for event_id in action_event_ids {
                self.record_event(&event_id, step_idx);
            }
            self.actions_by_id.insert(action_id, (step_idx, act_idx));
        }
        if ev.step.is_some() || ev.action.is_some() {
            self.record_event(&ev.event_id, step_idx);
        }
        if let Some(resp_id) = &ev.response_id {
            self.steps_by_response_id.insert(resp_id.clone(), step_idx);
            self.response_ids_by_step.insert(step_idx, resp_id.clone());
        }
    }
}

fn is_metrics_or_stop_only(step: &Step) -> bool {
    step.source == "agent"
        && step.content.is_empty()
        && step.actions.is_empty()
        && step.compaction.is_none()
        && step.error.is_none()
        && step.citations.is_empty()
        && step.agent_name.is_none()
        && step.model.is_none()
        && step.modified_fields.is_empty()
        && step.extensions.is_empty()
        && step.original_trajectory_id.is_none()
        && step.original_trajectory_reason.is_none()
        && step.start_time.is_none()
        && step.end_time.is_none()
        && (step.metrics.is_some() || step.stop_reason.is_some())
}

fn append_content_part(target: &mut Vec<ContentPart>, next: ContentPart) {
    if let Some(prev) = target.last_mut()
        && prev.is_fold_eligible()
        && next.is_fold_eligible()
    {
        if let (Some(prev_text), Some(next_text)) = (prev.text.as_mut(), next.text.as_deref()) {
            prev_text.push_str(next_text);
            return;
        }
        if let (Some(prev_r), Some(next_r)) = (prev.reasoning.as_mut(), next.reasoning.as_ref())
            && prev_r.signature.is_none()
            && next_r.signature.is_none()
            && prev_r.summarized.unwrap_or(false) == next_r.summarized.unwrap_or(false)
            && let (Some(pt), Some(nt)) = (prev_r.text.as_mut(), next_r.text.as_deref())
        {
            pt.push_str(nt);
            return;
        }
    }
    target.push(next);
}

fn append_output_part(target: &mut Vec<OutputContentPart>, next: OutputContentPart) {
    if let Some(prev) = target.last_mut()
        && prev.is_fold_eligible()
        && next.is_fold_eligible()
    {
        if let (Some(prev_text), Some(next_text)) = (prev.text.as_mut(), next.text.as_deref()) {
            prev_text.push_str(next_text);
            return;
        }
        if let (Some(prev_r), Some(next_r)) = (prev.reasoning.as_mut(), next.reasoning.as_ref())
            && prev_r.signature.is_none()
            && next_r.signature.is_none()
            && prev_r.summarized.unwrap_or(false) == next_r.summarized.unwrap_or(false)
            && let (Some(pt), Some(nt)) = (prev_r.text.as_mut(), next_r.text.as_deref())
        {
            pt.push_str(nt);
            return;
        }
    }
    target.push(next);
}

fn merge_action_in_place(target: &mut Action, incoming: &Action, event_id: &str, event_ts: &str) {
    if !target.event_ids.iter().any(|id| id == event_id) {
        target.event_ids.push(event_id.to_owned());
    }
    if incoming.action_type.is_some() {
        target.action_type.clone_from(&incoming.action_type);
    }
    if incoming.parent_action_id.is_some() {
        target
            .parent_action_id
            .clone_from(&incoming.parent_action_id);
    }
    if incoming.executor.is_some() {
        target.executor.clone_from(&incoming.executor);
    }
    if incoming.environment_name.is_some() {
        target
            .environment_name
            .clone_from(&incoming.environment_name);
    }
    if incoming.task_id.is_some() {
        target.task_id.clone_from(&incoming.task_id);
    }
    if incoming.task_detached == Some(true) {
        target.task_detached = Some(true);
    }
    if let Some(err) = &incoming.error {
        merge_error_info(target.error.get_or_insert_with(Default::default), err);
        target.errored = Some(true);
    } else if incoming.errored == Some(true) {
        target.errored = Some(true);
    } else if target.errored.is_none() && incoming.errored.is_some() {
        target.errored = incoming.errored;
    }
    if incoming.name.is_some() {
        target.name.clone_from(&incoming.name);
    }
    if incoming.uri.is_some() {
        target.uri.clone_from(&incoming.uri);
    }
    if incoming.arguments.is_some() {
        target.arguments.clone_from(&incoming.arguments);
    }
    if let Some(approval) = &incoming.approval {
        match target.approval.as_mut() {
            Some(dst) => merge_approval_info(dst, approval),
            None => target.approval = Some(approval.clone()),
        }
    }
    let has_output = !incoming.output.is_empty();
    for part in &incoming.output {
        append_output_part(&mut target.output, part.clone());
    }
    if let Some(inc_can) = &incoming.canonical {
        match target.canonical.as_mut() {
            None => target.canonical = Some(inc_can.clone()),
            Some(cur_can) => merge_canonical_action(cur_can, inc_can),
        }
    }
    if let Some(m) = &incoming.model {
        merge_model_metadata(target.model.get_or_insert_with(ModelMetadata::default), m);
    }
    if let Some(m) = &incoming.metrics {
        merge_step_metrics_snapshot(target.metrics.get_or_insert_with(StepMetrics::default), m);
    }
    if let Some(st) = &incoming.start_time {
        let mut slot = target.start_time.as_deref().map(|s| (0_i128, s.to_owned()));
        if let Some(cur) = &target.start_time {
            slot = None;
            update_earliest(&mut slot, cur);
        }
        update_earliest(&mut slot, st);
        target.start_time = slot.map(|(_, s)| s);
    }
    if let Some(et) = &incoming.end_time {
        advance_end_time(&mut target.end_time, et);
    } else if has_output && !event_ts.is_empty() {
        advance_end_time(&mut target.end_time, event_ts);
    }
    target.modified_fields.extend(
        incoming
            .modified_fields
            .iter()
            .map(|(k, v)| (k.clone(), v.clone())),
    );
    target.extensions.merge_from(&incoming.extensions);
}

fn active_canonical_variant(c: &CanonicalAction) -> Option<&str> {
    if c.shell_command.is_some() {
        Some("shell_command")
    } else if c.file_read.is_some() {
        Some("file_read")
    } else if c.file_write.is_some() {
        Some("file_write")
    } else if c.subagent.is_some() {
        Some("subagent")
    } else if c.task_status.is_some() {
        Some("task_status")
    } else if c.multi.is_some() {
        Some("multi")
    } else if c.extension.is_some() {
        Some("extension")
    } else if let Some((key, _)) = c.extra_variants.iter().next() {
        Some(key.as_str())
    } else {
        None
    }
}

fn merge_canonical_action(target: &mut CanonicalAction, incoming: &CanonicalAction) {
    if let Some(mcp) = &incoming.mcp {
        let dst = target.mcp.get_or_insert_with(Default::default);
        merge_optional(&mut dst.server_name, mcp.server_name.as_ref());
        merge_optional(&mut dst.tool_name, mcp.tool_name.as_ref());
        merge_optional(&mut dst.server_identifier, mcp.server_identifier.as_ref());
    }

    let target_variant = active_canonical_variant(target);
    let incoming_variant = active_canonical_variant(incoming);
    let same_variant = target_variant == incoming_variant
        || target_variant.is_none()
        || incoming_variant.is_none();

    if !same_variant {
        // Different semantic variant replaces prior variant so at most one stays populated.
        let preserved_mcp = target.mcp.take();
        let reason = incoming.reason.clone().or_else(|| target.reason.take());
        let mut preserved_ext = target.extensions.clone();
        preserved_ext.merge_from(&incoming.extensions);
        *target = incoming.clone();
        target.mcp = preserved_mcp;
        target.reason = reason;
        target.extensions = preserved_ext;
        return;
    }
    if target_variant.is_none() && incoming_variant.is_some() {
        // Upgrading from `mcp_tool`-only to a typed semantic variant clears stale `mcp_tool` type.
        target.action_type.clone_from(&incoming.action_type);
    }
    merge_optional(&mut target.reason, incoming.reason.as_ref());

    if let Some(sc) = &incoming.shell_command {
        let dst = target.shell_command.get_or_insert_with(Default::default);
        merge_optional(&mut dst.task_id, sc.task_id.as_ref());
        merge_optional(&mut dst.cwd, sc.cwd.as_ref());
        merge_optional(&mut dst.command, sc.command.as_ref());
        merge_optional(&mut dst.exit_code, sc.exit_code.as_ref());
        merge_optional(&mut dst.timeout_sec, sc.timeout_sec.as_ref());
    }
    if let Some(fr) = &incoming.file_read {
        let dst = target.file_read.get_or_insert_with(Default::default);
        merge_optional(&mut dst.scope, fr.scope.as_ref());
        merge_optional(&mut dst.path, fr.path.as_ref());
        merge_optional(&mut dst.line_start, fr.line_start.as_ref());
        merge_optional(&mut dst.line_end, fr.line_end.as_ref());
        merge_optional(&mut dst.digest, fr.digest.as_ref());
    }
    if let Some(fw) = &incoming.file_write {
        let dst = target.file_write.get_or_insert_with(Default::default);
        merge_optional(&mut dst.scope, fw.scope.as_ref());
        merge_optional(&mut dst.path, fw.path.as_ref());
        merge_optional(&mut dst.operation, fw.operation.as_ref());
        merge_optional(&mut dst.diff, fw.diff.as_ref());
        merge_optional(&mut dst.lines_added, fw.lines_added.as_ref());
        merge_optional(&mut dst.lines_deleted, fw.lines_deleted.as_ref());
        merge_optional(&mut dst.before_digest, fw.before_digest.as_ref());
        merge_optional(&mut dst.after_digest, fw.after_digest.as_ref());
    }
    if let Some(sub) = &incoming.subagent {
        let dst = target.subagent.get_or_insert_with(Default::default);
        merge_optional(&mut dst.trajectory_id, sub.trajectory_id.as_ref());
        merge_optional(&mut dst.uri, sub.uri.as_ref());
        merge_optional(&mut dst.agent_name, sub.agent_name.as_ref());
        merge_optional(&mut dst.agent_identifier, sub.agent_identifier.as_ref());
        merge_optional(&mut dst.prompt, sub.prompt.as_ref());
        merge_optional(&mut dst.usage, sub.usage.as_ref());
    }
    if let Some(ts) = &incoming.task_status {
        let dst = target.task_status.get_or_insert_with(Default::default);
        merge_optional(&mut dst.task_id, ts.task_id.as_ref());
        merge_optional(&mut dst.wait, ts.wait.as_ref());
        merge_optional(&mut dst.wait_timeout_sec, ts.wait_timeout_sec.as_ref());
    }
    if let Some(incoming) = &incoming.multi {
        let dst = target.multi.get_or_insert_with(Default::default);
        merge_optional(&mut dst.actions, incoming.actions.as_ref());
    }
    merge_optional(&mut target.extension, incoming.extension.as_ref());
    for (key, patch) in &incoming.extra_variants {
        if let Some(Value::Object(current)) = target.extra_variants.get_mut(key)
            && let Value::Object(fields) = patch
        {
            current.extend(
                fields
                    .iter()
                    .filter(|(_, value)| !value.is_null())
                    .map(|(key, value)| (key.clone(), value.clone())),
            );
        } else {
            target.extra_variants.insert(key.clone(), patch.clone());
        }
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_optional<T: Clone>(target: &mut Option<T>, incoming: Option<&T>) {
    if let Some(value) = incoming {
        match target {
            Some(current) => current.clone_from(value),
            None => *target = Some(value.clone()),
        }
    }
}

fn merge_step_metrics_snapshot(target: &mut StepMetrics, incoming: &StepMetrics) {
    if incoming.input_tokens.is_some() {
        target.input_tokens = incoming.input_tokens;
    }
    if incoming.output_tokens.is_some() {
        target.output_tokens = incoming.output_tokens;
    }
    if incoming.cache_read_tokens.is_some() {
        target.cache_read_tokens = incoming.cache_read_tokens;
    }
    if incoming.cache_write_tokens.is_some() {
        target.cache_write_tokens = incoming.cache_write_tokens;
    }
    if incoming.reasoning_tokens.is_some() {
        target.reasoning_tokens = incoming.reasoning_tokens;
    }
    if incoming.cost_usd.is_some() {
        target.cost_usd = incoming.cost_usd;
    }
    if incoming.cost_source.is_some() {
        target.cost_source.clone_from(&incoming.cost_source);
    }
    if incoming.retry_count.is_some() {
        target.retry_count = incoming.retry_count;
    }
    if incoming.time_to_first_token_ms.is_some() {
        target.time_to_first_token_ms = incoming.time_to_first_token_ms;
    }
    if incoming.duration_ms.is_some() {
        target.duration_ms = incoming.duration_ms;
    }
    if incoming.response_id.is_some() {
        target.response_id.clone_from(&incoming.response_id);
    }
    if !incoming.prompt_token_ids.is_empty() {
        target
            .prompt_token_ids
            .clone_from(&incoming.prompt_token_ids);
    }
    if !incoming.completion_token_ids.is_empty() {
        target
            .completion_token_ids
            .clone_from(&incoming.completion_token_ids);
    }
    if !incoming.logprobs.is_empty() {
        target.logprobs.clone_from(&incoming.logprobs);
    }
    if !incoming.granular.is_empty() {
        target.granular.clone_from(&incoming.granular);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_session_patch(target: &mut SessionPatch, incoming: &SessionPatch) {
    if incoming.title.is_some() {
        target.title.clone_from(&incoming.title);
    }
    if let Some(p) = &incoming.principal {
        merge_principal(target.principal.get_or_insert_with(Principal::default), p);
    }
    merge_optional(&mut target.tags, incoming.tags.as_ref());
    if incoming.final_metrics.is_some() {
        target.final_metrics.clone_from(&incoming.final_metrics);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_trajectory_base_patch(target: &mut TrajectoryPatch, incoming: &TrajectoryPatch) {
    if incoming.version.is_some() {
        target.version.clone_from(&incoming.version);
    }
    if incoming.title.is_some() {
        target.title.clone_from(&incoming.title);
    }
    if let Some(p) = &incoming.principal {
        merge_principal(target.principal.get_or_insert_with(Principal::default), p);
    }
    if let Some(agent) = &incoming.agent {
        merge_agent_metadata(
            target.agent.get_or_insert_with(AgentMetadata::default),
            agent,
        );
    }
    if let Some(environments) = &incoming.environments {
        upsert_environments(target.environments.get_or_insert_default(), environments);
    }
    merge_optional(&mut target.tags, incoming.tags.as_ref());
    if incoming.notes.is_some() {
        target.notes.clone_from(&incoming.notes);
    }
    target.modified_fields.extend(
        incoming
            .modified_fields
            .iter()
            .map(|(k, v)| (k.clone(), v.clone())),
    );
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_trajectory_trunk_patch(target: &mut TrajectoryPatch, incoming: &TrajectoryPatch) {
    if incoming.parent_trajectory_id.is_some() {
        target
            .parent_trajectory_id
            .clone_from(&incoming.parent_trajectory_id);
    }
    if incoming.parent_reason.is_some() {
        target.parent_reason.clone_from(&incoming.parent_reason);
    }
    if incoming.parent_event_id.is_some() {
        target.parent_event_id.clone_from(&incoming.parent_event_id);
    }
    if incoming.parent_action_id.is_some() {
        target
            .parent_action_id
            .clone_from(&incoming.parent_action_id);
    }
    if incoming.parent_steps_excluded.is_some() {
        target.parent_steps_excluded = incoming.parent_steps_excluded;
    }
    if incoming.status.is_some() {
        target.status.clone_from(&incoming.status);
    }
    if let Some(err) = &incoming.error {
        merge_error_info(target.error.get_or_insert_with(Default::default), err);
    }
    if incoming.final_metrics.is_some() {
        target.final_metrics.clone_from(&incoming.final_metrics);
    }
}

fn merge_agent_metadata(target: &mut AgentMetadata, incoming: &AgentMetadata) {
    if incoming.name.is_some() {
        target.name.clone_from(&incoming.name);
    }
    if incoming.version.is_some() {
        target.version.clone_from(&incoming.version);
    }
    if incoming.role.is_some() {
        target.role.clone_from(&incoming.role);
    }
    if incoming.identifier.is_some() {
        target.identifier.clone_from(&incoming.identifier);
    }
    if let Some(m) = &incoming.model {
        merge_model_metadata(target.model.get_or_insert_with(ModelMetadata::default), m);
    }
    if incoming.system_instructions.is_some() {
        target
            .system_instructions
            .clone_from(&incoming.system_instructions);
    }
    merge_catalog(
        &mut target.skills,
        incoming.skills.as_deref(),
        |item| &item.name,
        merge_skill_definition,
    );
    merge_catalog(
        &mut target.mcp_servers,
        incoming.mcp_servers.as_deref(),
        |item| &item.name,
        merge_mcp_server_definition,
    );
    merge_catalog(
        &mut target.subagents,
        incoming.subagents.as_deref(),
        |item| &item.name,
        merge_subagent_definition,
    );
    merge_catalog(
        &mut target.tools,
        incoming.tools.as_deref(),
        |item| &item.name,
        merge_tool_definition,
    );
    target.modified_fields.extend(
        incoming
            .modified_fields
            .iter()
            .map(|(k, v)| (k.clone(), v.clone())),
    );
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_catalog<T: Clone>(
    target: &mut Option<Vec<T>>,
    incoming: Option<&[T]>,
    name: impl Fn(&T) -> &str,
    merge: impl Fn(&mut T, &T),
) {
    let Some(incoming) = incoming else { return };
    let target = target.get_or_insert_default();
    if incoming.is_empty() {
        target.clear();
    }
    for item in incoming {
        if let Some(current) = target
            .iter_mut()
            .find(|current| name(current) == name(item))
        {
            merge(current, item);
        } else {
            target.push(item.clone());
        }
    }
}

fn merge_model_metadata(target: &mut ModelMetadata, incoming: &ModelMetadata) {
    if incoming.name.is_some() {
        target.name.clone_from(&incoming.name);
    }
    if incoming.provider.is_some() {
        target.provider.clone_from(&incoming.provider);
    }
    if incoming.version.is_some() {
        target.version.clone_from(&incoming.version);
    }
    if incoming.reasoning_effort.is_some() {
        target
            .reasoning_effort
            .clone_from(&incoming.reasoning_effort);
    }
    if incoming.reasoning_budget.is_some() {
        target.reasoning_budget = incoming.reasoning_budget;
    }
    if incoming.context_window_tokens.is_some() {
        target.context_window_tokens = incoming.context_window_tokens;
    }
    if !incoming.supported_modalities.is_empty() {
        target
            .supported_modalities
            .clone_from(&incoming.supported_modalities);
    }
    if incoming.parameters.is_some() {
        target.parameters.clone_from(&incoming.parameters);
    }
    if incoming.identifier.is_some() {
        target.identifier.clone_from(&incoming.identifier);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn upsert_environments(
    target: &mut Vec<EnvironmentDefinition>,
    incoming: &[EnvironmentDefinition],
) {
    if incoming.iter().all(|e| e.name.is_none()) {
        *target = incoming.to_vec();
        return;
    }
    for env in incoming {
        if let Some(name) = &env.name
            && let Some(existing) = target
                .iter_mut()
                .find(|e| e.name.as_deref() == Some(name.as_str()))
        {
            merge_environment_definition(existing, env);
        } else {
            target.push(env.clone());
        }
    }
}

const fn is_summary_only_compaction(step: &Step) -> bool {
    let Some(comp) = &step.compaction else {
        return false;
    };
    comp.summary.is_some()
        && comp.boundary.is_none()
        && comp.trigger.is_none()
        && comp.event_id_start.is_none()
        && comp.event_id_end.is_none()
}

fn merge_compaction_info(target: &mut CompactionInfo, incoming: &CompactionInfo) {
    if incoming.trigger.is_some() {
        target.trigger.clone_from(&incoming.trigger);
    }
    if incoming.boundary.is_some() {
        target.boundary.clone_from(&incoming.boundary);
    }
    if incoming.event_id_start.is_some() {
        target.event_id_start.clone_from(&incoming.event_id_start);
    }
    if incoming.event_id_end.is_some() {
        target.event_id_end.clone_from(&incoming.event_id_end);
    }
    if incoming.step_id_start.is_some() {
        target.step_id_start = incoming.step_id_start;
    }
    if incoming.step_id_end.is_some() {
        target.step_id_end = incoming.step_id_end;
    }
    if incoming.summary.is_some() {
        target.summary.clone_from(&incoming.summary);
    }
    if incoming.tokens_before.is_some() {
        target.tokens_before = incoming.tokens_before;
    }
    if incoming.tokens_after.is_some() {
        target.tokens_after = incoming.tokens_after;
    }
    if incoming.compaction_trajectory_id.is_some() {
        target
            .compaction_trajectory_id
            .clone_from(&incoming.compaction_trajectory_id);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_principal(target: &mut Principal, incoming: &Principal) {
    if incoming.identifier.is_some() {
        target.identifier.clone_from(&incoming.identifier);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_error_info(target: &mut ErrorInfo, incoming: &ErrorInfo) {
    if incoming.code.is_some() {
        target.code.clone_from(&incoming.code);
    }
    if incoming.message.is_some() {
        target.message.clone_from(&incoming.message);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_approval_info(target: &mut ApprovalInfo, incoming: &ApprovalInfo) {
    if !incoming.decision.is_empty() {
        target.decision.clone_from(&incoming.decision);
    }
    if !incoming.authority.is_empty() {
        target.authority.clone_from(&incoming.authority);
    }
    if incoming.reason.is_some() {
        target.reason.clone_from(&incoming.reason);
    }
    if incoming.reviewer.is_some() {
        target.reviewer.clone_from(&incoming.reviewer);
    }
    if incoming.decision_time.is_some() {
        target.decision_time.clone_from(&incoming.decision_time);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_skill_definition(target: &mut SkillDefinition, incoming: &SkillDefinition) {
    if incoming.description.is_some() {
        target.description.clone_from(&incoming.description);
    }
    if incoming.version.is_some() {
        target.version.clone_from(&incoming.version);
    }
    if incoming.uri.is_some() {
        target.uri.clone_from(&incoming.uri);
    }
    if incoming.identifier.is_some() {
        target.identifier.clone_from(&incoming.identifier);
    }
    if incoming.skill_type.is_some() {
        target.skill_type.clone_from(&incoming.skill_type);
    }
    if incoming.source.is_some() {
        target.source.clone_from(&incoming.source);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_mcp_server_definition(target: &mut McpServerDefinition, incoming: &McpServerDefinition) {
    if incoming.transport.is_some() {
        target.transport.clone_from(&incoming.transport);
    }
    if incoming.uri.is_some() {
        target.uri.clone_from(&incoming.uri);
    }
    if incoming.command.is_some() {
        target.command.clone_from(&incoming.command);
    }
    if !incoming.args.is_empty() {
        target.args.clone_from(&incoming.args);
    }
    if incoming.version.is_some() {
        target.version.clone_from(&incoming.version);
    }
    if incoming.identifier.is_some() {
        target.identifier.clone_from(&incoming.identifier);
    }
    if !incoming.tools.is_empty() {
        target.tools.clone_from(&incoming.tools);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_subagent_definition(target: &mut SubagentDefinition, incoming: &SubagentDefinition) {
    if incoming.description.is_some() {
        target.description.clone_from(&incoming.description);
    }
    if incoming.model_name.is_some() {
        target.model_name.clone_from(&incoming.model_name);
    }
    if incoming.system_instructions.is_some() {
        target
            .system_instructions
            .clone_from(&incoming.system_instructions);
    }
    if !incoming.allowed_tools.is_empty() {
        target.allowed_tools.clone_from(&incoming.allowed_tools);
    }
    if incoming.identifier.is_some() {
        target.identifier.clone_from(&incoming.identifier);
    }
    target.modified_fields.extend(
        incoming
            .modified_fields
            .iter()
            .map(|(k, v)| (k.clone(), v.clone())),
    );
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_tool_definition(target: &mut ToolDefinition, incoming: &ToolDefinition) {
    if incoming.title.is_some() {
        target.title.clone_from(&incoming.title);
    }
    if incoming.description.is_some() {
        target.description.clone_from(&incoming.description);
    }
    if incoming.input_schema.is_some() {
        target.input_schema.clone_from(&incoming.input_schema);
    }
    if incoming.output_schema.is_some() {
        target.output_schema.clone_from(&incoming.output_schema);
    }
    if incoming.annotations.is_some() {
        target.annotations.clone_from(&incoming.annotations);
    }
    if incoming.executor.is_some() {
        target.executor.clone_from(&incoming.executor);
    }
    if incoming.mcp_server.is_some() {
        target.mcp_server.clone_from(&incoming.mcp_server);
    }
    if incoming.identifier.is_some() {
        target.identifier.clone_from(&incoming.identifier);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_environment_definition(
    target: &mut EnvironmentDefinition,
    incoming: &EnvironmentDefinition,
) {
    if incoming.os.is_some() {
        target.os.clone_from(&incoming.os);
    }
    if incoming.os_version.is_some() {
        target.os_version.clone_from(&incoming.os_version);
    }
    if incoming.arch.is_some() {
        target.arch.clone_from(&incoming.arch);
    }
    if incoming.cwd.is_some() {
        target.cwd.clone_from(&incoming.cwd);
    }
    if incoming.shell.is_some() {
        target.shell.clone_from(&incoming.shell);
    }
    if incoming.identifier.is_some() {
        target.identifier.clone_from(&incoming.identifier);
    }
    if let Some(sb) = &incoming.sandbox {
        merge_sandbox_info(target.sandbox.get_or_insert_with(SandboxInfo::default), sb);
    }
    if let Some(vcs) = &incoming.vcs {
        merge_vcs_info(target.vcs.get_or_insert_with(VcsInfo::default), vcs);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_sandbox_info(target: &mut SandboxInfo, incoming: &SandboxInfo) {
    if incoming.sandbox_type.is_some() {
        target.sandbox_type.clone_from(&incoming.sandbox_type);
    }
    if incoming.image.is_some() {
        target.image.clone_from(&incoming.image);
    }
    if incoming.network_restricted.is_some() {
        target.network_restricted = incoming.network_restricted;
    }
    if incoming.filesystem_restricted.is_some() {
        target.filesystem_restricted = incoming.filesystem_restricted;
    }
    if !incoming.writable_roots.is_empty() {
        target.writable_roots.clone_from(&incoming.writable_roots);
    }
    if incoming.approval_mode.is_some() {
        target.approval_mode.clone_from(&incoming.approval_mode);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn merge_vcs_info(target: &mut VcsInfo, incoming: &VcsInfo) {
    if incoming.system.is_some() {
        target.system.clone_from(&incoming.system);
    }
    if incoming.repo_uri.is_some() {
        target.repo_uri.clone_from(&incoming.repo_uri);
    }
    if incoming.root_dir.is_some() {
        target.root_dir.clone_from(&incoming.root_dir);
    }
    if incoming.branch.is_some() {
        target.branch.clone_from(&incoming.branch);
    }
    if incoming.commit.is_some() {
        target.commit.clone_from(&incoming.commit);
    }
    if incoming.dirty.is_some() {
        target.dirty = incoming.dirty;
    }
    if incoming.diff.is_some() {
        target.diff.clone_from(&incoming.diff);
    }
    target.extensions.merge_from(&incoming.extensions);
}

fn steps_equal_ignoring_provenance(a: &Step, b: &Step) -> bool {
    a.step_id == b.step_id
        && a.event_ids == b.event_ids
        && a.source == b.source
        && a.agent_name == b.agent_name
        && a.start_time == b.start_time
        && a.end_time == b.end_time
        && a.model == b.model
        && a.compaction == b.compaction
        && a.content == b.content
        && a.actions == b.actions
        && a.citations == b.citations
        && a.error == b.error
        && a.stop_reason == b.stop_reason
        && a.metrics == b.metrics
        && a.modified_fields == b.modified_fields
        && a.extensions == b.extensions
}

fn advance_end_time(slot: &mut Option<String>, incoming: &str) {
    let mut best = None;
    if let Some(cur) = slot.as_deref() {
        update_latest(&mut best, cur);
    }
    update_latest(&mut best, incoming);
    *slot = best.map(|(_, s)| s);
}

fn populate_discriminators(steps: &mut [Step]) {
    for step in steps {
        for part in &mut step.content {
            part.populate_type();
        }
        for action in &mut step.actions {
            for out in &mut action.output {
                out.populate_type();
            }
            if let Some(canonical) = action.canonical.as_mut() {
                canonical.populate_type();
            }
        }
    }
}

fn materialize_range(steps: &PersistentSteps, start: usize) -> Vec<Step> {
    let start = start.min(steps.len());
    let mut materialized = Vec::with_capacity(steps.len() - start);
    for index in start..steps.len() {
        let mut step = steps.get(index).expect("step index in range").clone();
        step.step_id = Some(index + 1);
        materialized.push(step);
    }
    materialized
}

fn materialized_step(steps: &PersistentSteps, index: usize) -> Step {
    let mut step = steps.get(index).expect("step index in range").clone();
    step.step_id = Some(index + 1);
    populate_discriminators(std::slice::from_mut(&mut step));
    step
}

fn unchanged_delta_prefix(
    branch_steps: &PersistentSteps,
    prefix_step_count: usize,
    parent_steps: &[Step],
    parent_offset: usize,
    mut updated_indices: Vec<usize>,
) -> usize {
    let parent_available_end = parent_offset.saturating_add(parent_steps.len());
    let prefix_limit = prefix_step_count
        .min(branch_steps.len())
        .min(parent_available_end);
    updated_indices.retain(|&index| index >= parent_offset && index < prefix_limit);
    updated_indices.sort_unstable();
    updated_indices.dedup();
    for unchanged in updated_indices {
        let Some(parent_step) = parent_steps.get(unchanged - parent_offset) else {
            break;
        };
        if !steps_equal_ignoring_provenance(
            parent_step,
            &materialized_step(branch_steps, unchanged),
        ) {
            return unchanged;
        }
    }
    prefix_limit
}

fn collect_update_indices(
    mut update: Option<&std::sync::Arc<StepUpdate>>,
    stop_at: Option<&std::sync::Arc<StepUpdate>>,
    indices: &mut Vec<usize>,
) {
    while let Some(current) = update {
        if stop_at.is_some_and(|stop| std::sync::Arc::ptr_eq(current, stop)) {
            break;
        }
        indices.push(current.index);
        update = current.previous.as_ref();
    }
}

fn event_step_id(
    indices: &HashMap<&str, &PersistentMap<String, usize>>,
    trajectory_id: &str,
    event_id: &str,
) -> Option<usize> {
    indices.get(trajectory_id)?.get(event_id).copied()
}

fn action_step_id(
    indices: &HashMap<&str, &PersistentMap<String, (usize, usize)>>,
    trajectory_id: &str,
    action_id: &str,
) -> Option<usize> {
    indices
        .get(trajectory_id)?
        .get(action_id)
        .map(|&(step, _)| step + 1)
}

fn build_trajectory_from_patch(
    base: &TrajectoryPatch,
    trunk: Option<&TrajectoryPatch>,
    steps: &[Step],
    event_timestamps: &[String],
) -> Trajectory {
    let (mut start_time, mut end_time) = compute_step_time_bounds(steps);
    if steps.is_empty() && !event_timestamps.is_empty() {
        let mut earliest = None;
        let mut latest = None;
        for ts in event_timestamps {
            update_earliest(&mut earliest, ts);
            update_latest(&mut latest, ts);
        }
        if start_time.is_none() {
            start_time = earliest.map(|(_, s)| s);
        }
        if end_time.is_none() {
            end_time = latest.map(|(_, s)| s);
        }
    }

    let status = trunk
        .and_then(|t| t.status.clone())
        .unwrap_or_else(|| derive_trajectory_status(steps));

    let final_metrics = trunk
        .and_then(|t| t.final_metrics.clone())
        .unwrap_or_else(|| {
            compute_final_metrics(steps, start_time.as_deref(), end_time.as_deref())
        });

    Trajectory::builder()
        .maybe_parent_trajectory_id(trunk.and_then(|t| t.parent_trajectory_id.clone()))
        .maybe_parent_reason(trunk.and_then(|t| t.parent_reason.clone()))
        .maybe_parent_event_id(trunk.and_then(|t| t.parent_event_id.clone()))
        .maybe_parent_action_id(trunk.and_then(|t| t.parent_action_id.clone()))
        .maybe_parent_steps_excluded(trunk.and_then(|t| t.parent_steps_excluded))
        .maybe_version(base.version.clone())
        .maybe_title(base.title.clone())
        .maybe_principal(base.principal.clone())
        .status(status)
        .maybe_error(trunk.and_then(|t| t.error.clone()).or_else(|| {
            steps
                .last()
                .filter(|step| step.stop_reason.as_deref() == Some("errored"))
                .and_then(|step| step.error.clone())
        }))
        .maybe_start_time(start_time)
        .maybe_end_time(end_time)
        .maybe_agent(base.agent.clone())
        .environments(base.environments.clone().unwrap_or_default())
        .step_count(steps.len())
        .maybe_first_step_id(steps.first().and_then(|s| s.step_id))
        .final_metrics(final_metrics)
        .tags(base.tags.clone().unwrap_or_default())
        .maybe_notes(base.notes.clone())
        .modified_fields(base.modified_fields.clone())
        .extensions(base.extensions.clone())
        .build()
}

fn resolve_lineage_and_compaction(
    trajectories: &mut [TrajectoryWithSteps],
    trajectory_ids: &[String],
    trajectory_event_indices: &[PersistentMap<String, usize>],
    trajectory_action_indices: &[PersistentMap<String, (usize, usize)>],
    moved_event_owner: &HashMap<(String, String), String>,
    moved_action_owner: &HashMap<(String, String), String>,
    pre_step_events: &HashMap<String, HashSet<String>>,
) -> Result<()> {
    let event_indices: HashMap<&str, &PersistentMap<String, usize>> = trajectory_ids
        .iter()
        .map(String::as_str)
        .zip(trajectory_event_indices)
        .collect();
    let action_indices: HashMap<&str, &PersistentMap<String, (usize, usize)>> = trajectory_ids
        .iter()
        .map(String::as_str)
        .zip(trajectory_action_indices)
        .collect();

    // Re-parent external trajectories whose `parent_event_id` or `parent_action_id`
    // moved onto a displaced branch during DAG linearization.
    for tws in trajectories.iter_mut() {
        let Some(pid) = tws.trajectory.parent_trajectory_id.clone() else {
            continue;
        };
        if let Some(peid) = &tws.trajectory.parent_event_id
            && event_step_id(&event_indices, &pid, peid).is_none()
            && let Some(new_pid) = moved_event_owner.get(&(pid.clone(), peid.clone()))
        {
            tws.trajectory.parent_trajectory_id = Some(new_pid.clone());
        } else if let Some(paid) = &tws.trajectory.parent_action_id
            && action_step_id(&action_indices, &pid, paid).is_none()
            && let Some(new_pid) = moved_action_owner.get(&(pid, paid.clone()))
        {
            tws.trajectory.parent_trajectory_id = Some(new_pid.clone());
        }
    }

    let parent_map: HashMap<String, Option<String>> = trajectories
        .iter()
        .map(|t| {
            (
                t.trajectory_id.clone(),
                t.trajectory.parent_trajectory_id.clone(),
            )
        })
        .collect();

    let mut children_by_parent: HashMap<String, Vec<String>> = HashMap::new();
    for tws in trajectories.iter() {
        if let Some(pid) = &tws.trajectory.parent_trajectory_id {
            children_by_parent
                .entry(pid.clone())
                .or_default()
                .push(tws.trajectory_id.clone());
        }
    }

    for tws in trajectories.iter_mut() {
        // Resolve parent_step_id if unset.
        if tws.trajectory.parent_step_id.is_none()
            && let Some(pid) = &tws.trajectory.parent_trajectory_id
        {
            if let Some(peid) = &tws.trajectory.parent_event_id {
                tws.trajectory.parent_step_id = event_step_id(&event_indices, pid, peid);
            } else if let Some(paid) = &tws.trajectory.parent_action_id {
                tws.trajectory.parent_step_id = action_step_id(&action_indices, pid, paid);
            }
        }

        // Compute ancestor_trajectory_ids and trajectory_depth.
        let mut ancestors = Vec::new();
        let mut cur = tws.trajectory.parent_trajectory_id.as_deref();
        let mut visited = HashSet::new();
        while let Some(pid) = cur {
            if !visited.insert(pid) {
                return Err(crate::Error::Invalid(format!(
                    "trajectory parent cycle at {pid}"
                )));
            }
            ancestors.push(pid.to_owned());
            cur = parent_map.get(pid).and_then(Option::as_deref);
        }
        ancestors.reverse();
        tws.trajectory.trajectory_depth = Some(ancestors.len());
        tws.trajectory.ancestor_trajectory_ids = Some(ancestors);

        if let Some(children) = children_by_parent.get(&tws.trajectory_id) {
            tws.trajectory.child_trajectory_ids.clone_from(children);
        }

        // Resolve CompactionInfo step_id_start / step_id_end.
        let pre_events = pre_step_events.get(&tws.trajectory_id);
        for step in &mut tws.steps {
            if let Some(comp) = step.compaction.as_mut() {
                if comp.step_id_start.is_none()
                    && let Some(eid) = &comp.event_id_start
                {
                    comp.step_id_start = event_step_id(&event_indices, &tws.trajectory_id, eid)
                        .or_else(|| pre_events.is_some_and(|s| s.contains(eid)).then_some(1));
                }
                if comp.step_id_end.is_none()
                    && let Some(eid) = &comp.event_id_end
                {
                    comp.step_id_end = event_step_id(&event_indices, &tws.trajectory_id, eid)
                        .or_else(|| pre_events.is_some_and(|s| s.contains(eid)).then_some(1));
                }
            }
        }
    }
    Ok(())
}
