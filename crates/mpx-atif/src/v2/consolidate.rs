//! Normative 3-Phase Stream Consolidation Algorithm (`events` -> `trajectories`) per RFC 0004.

use std::collections::{BTreeMap, HashMap, HashSet};

use bon::Builder;
use serde_json::Value;

use crate::Result;

use super::{
    events::MPX_EVENT_NAMESPACE,
    project::{
        build_manifest, build_session_record, compute_final_metrics, compute_step_time_bounds,
        derive_trajectory_status, update_earliest, update_latest,
    },
    truncate::{OffloadedBlob, TruncationConfig, apply_truncation},
    wire::{
        Action, AgentMetadata, ApprovalInfo, AtifEventsDocument, AtifTrajectoriesDocument,
        CanonicalAction, CompactionInfo, ContentPart, DocumentMeta, DocumentType,
        EnvironmentDefinition, McpServerDefinition, ModelMetadata, OutputContentPart, Principal,
        SCHEMA_VERSION, SandboxInfo, SessionPatch, SkillDefinition, Step, StepMetrics,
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

/// Deterministically consolidates an ATIF v2.0 `events` document into a `trajectories` document.
///
/// Implements RFC 0004 Phases 1–3:
/// 1. DAG Linearization (winning trunk + off-trunk rewind/retry branches)
/// 2. 3-State Turn Machine (`IDLE`, `GENERATING`, `OBSERVED`) with `R2`–`R10` folding
/// 3. Derived fields (`type` discriminators, `step_id`, lineage, status, metrics, truncation, manifest)
///
/// # Errors
/// Returns an error if consolidation encounters an unrecoverable structural error.
#[allow(clippy::too_many_lines)]
pub fn consolidate_events(
    events_doc: &AtifEventsDocument,
    options: &ConsolidateOptions,
) -> Result<(AtifTrajectoriesDocument, Vec<OffloadedBlob>)> {
    let mut seen_session_events: HashSet<(String, String)> = HashSet::new();
    let mut seen_traj_events: HashSet<(String, String)> = HashSet::new();
    let mut session_patches: BTreeMap<String, SessionPatch> = BTreeMap::new();
    let mut traj_states: Vec<(String, TrajectoryStreamState)> = Vec::new();
    let mut traj_idx_by_id: HashMap<String, usize> = HashMap::new();

    // Phase 1: Ingest & DAG linearization per trajectory_id.
    for rec in &events_doc.events {
        let ev = &rec.event;

        // Session patch event.
        if let Some(sp) = &ev.session {
            if let Some(sid) = &rec.session_id
                && seen_session_events.insert((sid.clone(), ev.event_id.clone()))
            {
                let entry = session_patches.entry(sid.clone()).or_default();
                merge_session_patch(entry, sp);
            }
            continue;
        }

        let Some(tid) = rec.trajectory_id.as_ref() else {
            continue;
        };
        if !seen_traj_events.insert((tid.clone(), ev.event_id.clone())) {
            continue;
        }

        let idx = if let Some(&idx) = traj_idx_by_id.get(tid) {
            idx
        } else {
            let idx = traj_states.len();
            traj_idx_by_id.insert(tid.clone(), idx);
            traj_states.push((
                tid.clone(),
                TrajectoryStreamState::new(rec.session_id.clone()),
            ));
            idx
        };

        let state = &mut traj_states[idx].1;
        if state.session_id.is_none() && rec.session_id.is_some() {
            state.session_id.clone_from(&rec.session_id);
        }
        state.ingest_event(ev);
    }

    // Collect all trajectory IDs so extracted branch IDs never collide.
    let mut used_ids: HashSet<String> = traj_states.iter().map(|(id, _)| id.clone()).collect();
    let mut all_trajectories: Vec<TrajectoryWithSteps> = Vec::new();
    let mut event_to_step: HashMap<(String, String), usize> = HashMap::new();
    let mut action_to_step: HashMap<(String, String), usize> = HashMap::new();
    let mut moved_event_owner: HashMap<(String, String), String> = HashMap::new();
    let mut moved_action_owner: HashMap<(String, String), String> = HashMap::new();
    let mut pre_step_events: HashMap<String, HashSet<String>> = HashMap::new();
    let mut branch_counters: HashMap<(String, String), usize> = HashMap::new();

    for (tid, state) in &traj_states {
        pre_step_events.insert(tid.clone(), state.pre_step_trajectory_events.clone());

        // Winning trunk event chain.
        let trunk_chain = state.extract_chain(state.head.as_deref(), None);
        let mut trunk_machine = TurnMachine::new();
        let mut trunk_event_snaps: Vec<(String, TurnMachine)> = Vec::with_capacity(trunk_chain.len());

        for eid in &trunk_chain {
            if let Some(ev) = state.events.get(eid) {
                trunk_machine.fold(ev);
                trunk_event_snaps.push((eid.clone(), trunk_machine.clone()));
            }
        }
        let mut trunk_steps = trunk_machine.finish();
        assign_step_ids(&mut trunk_steps);
        populate_discriminators(&mut trunk_steps);

        // Index trunk event_id -> step_id and action_id -> step_id.
        index_steps(tid, &trunk_steps, &mut event_to_step, &mut action_to_step);

        let trunk_traj = build_trajectory_from_patch(
            &state.base_patch,
            Some(&state.trunk_patch),
            &trunk_steps,
            &state.event_timestamps,
        );
        let trunk_idx = all_trajectories.len();
        all_trajectories.push(
            TrajectoryWithSteps::builder()
                .maybe_session_id(state.session_id.clone())
                .trajectory_id(tid.clone())
                .trajectory(trunk_traj)
                .steps(trunk_steps)
                .build(),
        );

        // Map every visited event_id -> (owning_trajectory_id, all_trajectories idx, TurnMachine snapshot).
        let mut node_snapshots: HashMap<String, (String, usize, TurnMachine)> = HashMap::new();
        for (eid, snap) in trunk_event_snaps {
            node_snapshots.insert(eid, (tid.clone(), trunk_idx, snap));
        }

        // Extract off-trunk displaced branches in chronological order.
        let trunk_set: HashSet<String> = trunk_chain.iter().cloned().collect();
        let mut visited_nodes: HashSet<String> = trunk_set;

        for (leaf_id, branch_reason) in &state.displaced_tips {
            if visited_nodes.contains(leaf_id) {
                continue;
            }
            let (fork_event_id, branch_events) =
                state.extract_branch_to_ancestor(leaf_id, &visited_nodes);
            if branch_events.is_empty() {
                continue;
            }
            for eid in &branch_events {
                visited_nodes.insert(eid.clone());
            }

            // Clone Phase 2 machine state at E_fork (on trunk or an earlier branch), or fresh at root.
            let (parent_tid, parent_traj_idx, mut branch_machine, prefix_step_count) =
                if let Some(ref fork_id) = fork_event_id
                    && let Some((owner_tid, owner_idx, snap)) = node_snapshots.get(fork_id)
                {
                    let mut cloned = snap.clone();
                    let prefix_count = cloned.closed_and_open_count();
                    cloned.mark_existing_copied(owner_tid);
                    (owner_tid.clone(), *owner_idx, cloned, prefix_count)
                } else {
                    (tid.clone(), trunk_idx, TurnMachine::new(), 0)
                };

            let mut branch_event_snaps: Vec<(String, TurnMachine)> =
                Vec::with_capacity(branch_events.len());
            let mut branch_timestamps: Vec<String> = Vec::new();
            for eid in &branch_events {
                if let Some(ev) = state.events.get(eid) {
                    if !ev.timestamp.is_empty() {
                        branch_timestamps.push(ev.timestamp.clone());
                    }
                    branch_machine.fold(ev);
                    branch_event_snaps.push((eid.clone(), branch_machine.clone()));
                }
            }
            let mut full_branch_steps = branch_machine.finish();
            assign_step_ids(&mut full_branch_steps);
            populate_discriminators(&mut full_branch_steps);

            // Determine parent_reason: explicit or "retry" (single replaced agent step) vs "rewind".
            let diverged_slice = &full_branch_steps[prefix_step_count.min(full_branch_steps.len())..];
            let reason = branch_reason.clone().unwrap_or_else(|| {
                if diverged_slice.len() == 1 && diverged_slice[0].source == "agent" {
                    "retry".to_owned()
                } else {
                    "rewind".to_owned()
                }
            });

            // Stamp copied reason on pre-fork steps.
            let prefix_len = prefix_step_count.min(full_branch_steps.len());
            for step in full_branch_steps.iter_mut().take(prefix_len) {
                if step.original_trajectory_id.is_some() {
                    step.original_trajectory_reason = Some(reason.clone());
                }
            }

            let counter = branch_counters
                .entry((parent_tid.clone(), reason.clone()))
                .or_insert(0);
            *counter += 1;
            let mut branch_tid = format!("{parent_tid}#{reason}-{counter}");
            while !used_ids.insert(branch_tid.clone()) {
                *counter += 1;
                branch_tid = format!("{parent_tid}#{reason}-{counter}");
            }

            // Compaction events can refer to inherited steps omitted from the Delta.
            index_steps(
                &branch_tid,
                &full_branch_steps,
                &mut event_to_step,
                &mut action_to_step,
            );

            // Apply Delta Mode if enabled and pre-fork steps exist.
            let mut parent_steps_excluded = None;
            let branch_steps = if options.delta_mode && prefix_step_count > 0 {
                // Keep from first diverged step (comparing against parent's finalized steps).
                let parent_steps = &all_trajectories[parent_traj_idx].steps;
                let parent_offset = all_trajectories[parent_traj_idx]
                    .trajectory
                    .first_step_id
                    .unwrap_or(1)
                    .saturating_sub(1);
                let unchanged_prefix = full_branch_steps
                    .iter()
                    .take(prefix_step_count)
                    .enumerate()
                    .take_while(|(idx, b)| {
                        if *idx < parent_offset {
                            // Inherited from parent's own omitted Delta prefix; unchanged by construction.
                            true
                        } else {
                            parent_steps
                                .get(*idx - parent_offset)
                                .is_some_and(|p| steps_equal_ignoring_provenance(p, b))
                        }
                    })
                    .count();
                if unchanged_prefix > 0 {
                    parent_steps_excluded = Some(true);
                    full_branch_steps.split_off(unchanged_prefix)
                } else {
                    full_branch_steps
                }
            } else {
                full_branch_steps
            };

            let parent_step_id = fork_event_id.as_ref().and_then(|feid| {
                event_to_step
                    .get(&(parent_tid.clone(), feid.clone()))
                    .copied()
                    .or_else(|| (prefix_step_count > 0).then_some(prefix_step_count))
            });

            for eid in &branch_events {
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

            let branch_idx = all_trajectories.len();
            for (eid, snap) in branch_event_snaps {
                node_snapshots.insert(eid, (branch_tid.clone(), branch_idx, snap));
            }

            all_trajectories.push(
                TrajectoryWithSteps::builder()
                    .maybe_session_id(state.session_id.clone())
                    .trajectory_id(branch_tid)
                    .trajectory(branch_traj)
                    .steps(branch_steps)
                    .build(),
            );
        }
    }

    // Phase 3: Resolve transitive lineage, parent_step_id, compaction ranges, and rollups.
    resolve_lineage_and_compaction(
        &mut all_trajectories,
        &event_to_step,
        &action_to_step,
        &moved_event_owner,
        &moved_action_owner,
        &pre_step_events,
    );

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
            if !patch.tags.is_empty() {
                rec.session.tags.clone_from(&patch.tags);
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
    action_decl_event: HashMap<String, String>,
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
            action_decl_event: HashMap::new(),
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
            if let Some(decl_id) = self.action_decl_event.get(&action.action_id).cloned()
                && !self.is_on_active_chain(&decl_id)
            {
                // Attach to displaced branch owning `decl_id` without moving trunk head.
                if let Some(tip_idx) = self
                    .displaced_tips
                    .iter()
                    .position(|(tip, _)| self.is_ancestor_of(&decl_id, tip))
                {
                    let old_tip = self.displaced_tips[tip_idx].0.clone();
                    self.prev.insert(ev.event_id.clone(), Some(old_tip));
                    self.displaced_tips[tip_idx].0.clone_from(&ev.event_id);
                    return;
                }
            }
            self.prev.insert(ev.event_id.clone(), self.head.clone());
            self.head = Some(ev.event_id.clone());
            self.action_decl_event
                .entry(action.action_id.clone())
                .or_insert_with(|| ev.event_id.clone());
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
                self.action_decl_event
                    .entry(action.action_id.clone())
                    .or_insert_with(|| ev.event_id.clone());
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnState {
    Idle,
    Generating,
    Observed,
}

#[derive(Debug, Clone)]
struct TurnMachine {
    state: TurnState,
    steps: Vec<Step>,
    current_step: Option<usize>,
    actions_by_id: HashMap<String, (usize, usize)>,
    steps_by_response_id: HashMap<String, usize>,
}

impl TurnMachine {
    fn new() -> Self {
        Self {
            state: TurnState::Idle,
            steps: Vec::new(),
            current_step: None,
            actions_by_id: HashMap::new(),
            steps_by_response_id: HashMap::new(),
        }
    }

    const fn closed_and_open_count(&self) -> usize {
        self.steps.len()
    }

    fn mark_existing_copied(&mut self, parent_id: &str) {
        for step in &mut self.steps {
            if step.original_trajectory_id.is_none() {
                step.original_trajectory_id = Some(parent_id.to_owned());
            }
        }
    }

    fn finish(self) -> Vec<Step> {
        self.steps
    }

    #[allow(clippy::too_many_lines)]
    fn fold(&mut self, ev: &TrajectoryEvent) {
        // R2: `{ action }` for existing `action_id`.
        if let Some(incoming_action) = &ev.action
            && let Some(&(step_idx, act_idx)) = self.actions_by_id.get(&incoming_action.action_id)
        {
            let advances_time =
                incoming_action.end_time.is_some() || !incoming_action.output.is_empty();
            let step = &mut self.steps[step_idx];
            let action = &mut step.actions[act_idx];
            merge_action_in_place(action, incoming_action, &ev.event_id, &ev.timestamp);
            if advances_time && let Some(act_end) = &action.end_time {
                advance_end_time(&mut step.end_time, act_end);
            }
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
            // summary-only compaction event (RFC 0004 R3/R4).
            if incoming_step.source == "system"
                && is_summary_only_compaction(incoming_step)
                && let Some(prev) = self.steps.last_mut()
                && prev.source == "system"
                && prev
                    .compaction
                    .as_ref()
                    .is_some_and(|c| c.summary.is_none())
            {
                if !prev.event_ids.contains(&ev.event_id) {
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
                prev.truncated_fields.extend(
                    incoming_step
                        .truncated_fields
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone())),
                );
                prev.extensions.merge_from(&incoming_step.extensions);
                self.state = TurnState::Idle;
                return;
            }

            let mut step = incoming_step.clone();
            if step.event_ids.is_empty() {
                step.event_ids.push(ev.event_id.clone());
            }
            if step.start_time.is_none() && !ev.timestamp.is_empty() {
                step.start_time = Some(ev.timestamp.clone());
            }
            if step.end_time.is_none() && !ev.timestamp.is_empty() {
                step.end_time = Some(ev.timestamp.clone());
            }
            let step_idx = self.steps.len();
            for (act_idx, act) in step.actions.iter_mut().enumerate() {
                if act.event_ids.is_empty() {
                    act.event_ids.push(ev.event_id.clone());
                }
                self.actions_by_id
                    .insert(act.action_id.clone(), (step_idx, act_idx));
            }
            self.steps.push(step);
            self.state = TurnState::Idle;
            return;
        }

        // Projected agent events contain complete turns, including metrics-only responses.
        let complete_step = ev
            .extensions
            .namespace(MPX_EVENT_NAMESPACE)
            .is_some_and(|fields| fields.get("complete_step") == Some(&Value::Bool(true)));

        // R5: `response_id` matches existing step $S_k$.
        if !complete_step
            && let Some(resp_id) = &ev.response_id
            && let Some(&step_idx) = self.steps_by_response_id.get(resp_id)
        {
            self.merge_into_step(step_idx, ev);
            return;
        }

        // R9: An unkeyed metrics or stop update belongs to the open or latest agent step.
        if !complete_step
            && ev.response_id.is_none()
            && let Some(incoming_step) = &ev.step
            && is_metrics_or_stop_only(incoming_step)
        {
            let target = self.current_step.or_else(|| {
                self.steps
                    .iter()
                    .rposition(|s| s.source == "agent")
            });
            if let Some(step_idx) = target {
                self.merge_into_step(step_idx, ev);
            }
            return;
        }

        // R7: In GENERATING, coalesce if response_id matches or (response_id unset && S.stop_reason unset).
        if !complete_step
            && self.state == TurnState::Generating
            && let Some(step_idx) = self.current_step
        {
            let current_resp_id = self.steps[step_idx]
                .metrics
                .as_ref()
                .and_then(|m| m.response_id.as_deref());
            let resp_matches = ev.response_id.is_some()
                && current_resp_id == ev.response_id.as_deref();
            let unkeyed_open =
                ev.response_id.is_none() && self.steps[step_idx].stop_reason.is_none();
            if resp_matches || unkeyed_open {
                self.merge_into_step(step_idx, ev);
                return;
            }
        }

        // R6/R8/R10: Open a new agent step $S'$.
        let step_idx = self.steps.len();
        let new_step = Step::builder().source("agent").build();
        self.steps.push(new_step);
        self.current_step = Some(step_idx);
        if let Some(resp_id) = &ev.response_id {
            self.steps_by_response_id.insert(resp_id.clone(), step_idx);
        }
        self.merge_into_step(step_idx, ev);
        self.state = TurnState::Generating;
    }

    #[allow(clippy::too_many_lines)]
    fn merge_into_step(&mut self, step_idx: usize, ev: &TrajectoryEvent) {
        if let Some(inc) = &ev.step {
            for action in &inc.actions {
                if let Some(&(owner_step_idx, act_idx)) = self.actions_by_id.get(&action.action_id)
                {
                    let owner = &mut self.steps[owner_step_idx];
                    merge_action_in_place(
                        &mut owner.actions[act_idx],
                        action,
                        &ev.event_id,
                        &ev.timestamp,
                    );
                } else {
                    let mut cloned = action.clone();
                    if cloned.event_ids.is_empty() {
                        cloned.event_ids.push(ev.event_id.clone());
                    }
                    let act_idx = self.steps[step_idx].actions.len();
                    self.actions_by_id
                        .insert(cloned.action_id.clone(), (step_idx, act_idx));
                    self.steps[step_idx].actions.push(cloned);
                }
            }
        }

        let step = &mut self.steps[step_idx];
        if (!step.event_ids.contains(&ev.event_id) && ev.step.is_some())
            || (step.event_ids.is_empty() && ev.action.is_some())
        {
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
            if inc.agent_name.is_some() {
                step.agent_name.clone_from(&inc.agent_name);
            }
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
            step.truncated_fields
                .extend(inc.truncated_fields.iter().map(|(k, v)| (k.clone(), v.clone())));
            step.extensions.merge_from(&inc.extensions);
        }

        if let Some(action) = &ev.action {
            let mut cloned = action.clone();
            if cloned.event_ids.is_empty() {
                cloned.event_ids.push(ev.event_id.clone());
            }
            let act_idx = step.actions.len();
            let aid = cloned.action_id.clone();
            self.actions_by_id.insert(aid.clone(), (step_idx, act_idx));
            step.actions.push(cloned);
            let has_marker = step
                .content
                .iter()
                .any(|p| p.action_id.as_deref() == Some(aid.as_str()));
            if !has_marker {
                step.content.push(ContentPart::action(aid));
            }
        }

        // Propagate `ev.response_id` onto `Step.metrics.response_id` ONLY when `Step.metrics`
        // is already present and `metrics.response_id` is unset (RFC 0004).
        if let Some(resp_id) = &ev.response_id {
            self.steps_by_response_id.insert(resp_id.clone(), step_idx);
            if let Some(metrics) = step.metrics.as_mut()
                && metrics.response_id.is_none()
            {
                metrics.response_id = Some(resp_id.clone());
            }
        }
    }
}

fn is_metrics_or_stop_only(step: &Step) -> bool {
    step.source == "agent"
        && step.content.is_empty()
        && step.actions.is_empty()
        && step.compaction.is_none()
        && step.error.is_none()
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

fn merge_action_in_place(
    target: &mut Action,
    incoming: &Action,
    event_id: &str,
    event_ts: &str,
) {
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
    target.truncated_fields.extend(
        incoming
            .truncated_fields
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
        if mcp.server.is_some() {
            dst.server.clone_from(&mcp.server);
        }
        if mcp.tool.is_some() {
            dst.tool.clone_from(&mcp.tool);
        }
        if mcp.server_identifier.is_some() {
            dst.server_identifier.clone_from(&mcp.server_identifier);
        }
    }

    let target_variant = active_canonical_variant(target);
    let incoming_variant = active_canonical_variant(incoming);
    let same_variant = target_variant == incoming_variant
        || target_variant.is_none()
        || incoming_variant.is_none();

    if !same_variant {
        // Different semantic variant replaces prior variant so at most one stays populated.
        let preserved_mcp = target.mcp.clone();
        let mut preserved_ext = target.extensions.clone();
        preserved_ext.merge_from(&incoming.extensions);
        *target = incoming.clone();
        if target.mcp.is_none() {
            target.mcp = preserved_mcp;
        }
        target.extensions = preserved_ext;
        return;
    }
    if target_variant.is_none() && incoming_variant.is_some() {
        // Upgrading from `mcp_tool`-only to a typed semantic variant clears stale `mcp_tool` type.
        target.action_type.clone_from(&incoming.action_type);
    }

    if let Some(sc) = &incoming.shell_command {
        let dst = target.shell_command.get_or_insert_with(Default::default);
        if sc.cwd.is_some() {
            dst.cwd.clone_from(&sc.cwd);
        }
        if sc.command.is_some() {
            dst.command.clone_from(&sc.command);
        }
        if sc.exit_code.is_some() {
            dst.exit_code = sc.exit_code;
        }
    }
    if let Some(fr) = &incoming.file_read {
        let dst = target.file_read.get_or_insert_with(Default::default);
        if fr.scope.is_some() {
            dst.scope.clone_from(&fr.scope);
        }
        if fr.path.is_some() {
            dst.path.clone_from(&fr.path);
        }
    }
    if let Some(fw) = &incoming.file_write {
        let dst = target.file_write.get_or_insert_with(Default::default);
        if fw.path.is_some() {
            dst.path.clone_from(&fw.path);
        }
    }
    if let Some(sub) = &incoming.subagent {
        let dst = target.subagent.get_or_insert_with(Default::default);
        if sub.trajectory_id.is_some() {
            dst.trajectory_id.clone_from(&sub.trajectory_id);
        }
        if sub.uri.is_some() {
            dst.uri.clone_from(&sub.uri);
        }
        if sub.role.is_some() {
            dst.role.clone_from(&sub.role);
        }
    }
    if let Some(ts) = &incoming.task_status {
        let dst = target.task_status.get_or_insert_with(Default::default);
        if ts.task_id.is_some() {
            dst.task_id.clone_from(&ts.task_id);
        }
        if ts.status.is_some() {
            dst.status.clone_from(&ts.status);
        }
    }
    if incoming.multi.is_some() {
        target.multi.clone_from(&incoming.multi);
    }
    if incoming.extension.is_some() {
        target.extension.clone_from(&incoming.extension);
    }
    for (k, v) in &incoming.extra_variants {
        target.extra_variants.insert(k.clone(), v.clone());
    }
    target.extensions.merge_from(&incoming.extensions);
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
        target.prompt_token_ids.clone_from(&incoming.prompt_token_ids);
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
    if !incoming.tags.is_empty() {
        target.tags.clone_from(&incoming.tags);
    }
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
        merge_agent_metadata(target.agent.get_or_insert_with(AgentMetadata::default), agent);
    }
    if !incoming.environments.is_empty() {
        upsert_environments(&mut target.environments, &incoming.environments);
    }
    if !incoming.tags.is_empty() {
        target.tags.clone_from(&incoming.tags);
    }
    if incoming.notes.is_some() {
        target.notes.clone_from(&incoming.notes);
    }
    target.truncated_fields.extend(
        incoming
            .truncated_fields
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
    for skill in &incoming.skills {
        if let Some(existing) = target.skills.iter_mut().find(|s| s.name == skill.name) {
            merge_skill_definition(existing, skill);
        } else {
            target.skills.push(skill.clone());
        }
    }
    for server in &incoming.mcp_servers {
        if let Some(existing) = target
            .mcp_servers
            .iter_mut()
            .find(|s| s.name == server.name)
        {
            merge_mcp_server_definition(existing, server);
        } else {
            target.mcp_servers.push(server.clone());
        }
    }
    for sub in &incoming.subagents {
        if let Some(existing) = target.subagents.iter_mut().find(|s| s.name == sub.name) {
            merge_subagent_definition(existing, sub);
        } else {
            target.subagents.push(sub.clone());
        }
    }
    for tool in &incoming.tools {
        if let Some(existing) = target.tools.iter_mut().find(|t| t.name == tool.name) {
            merge_tool_definition(existing, tool);
        } else {
            target.tools.push(tool.clone());
        }
    }
    target.truncated_fields.extend(
        incoming
            .truncated_fields
            .iter()
            .map(|(k, v)| (k.clone(), v.clone())),
    );
    target.extensions.merge_from(&incoming.extensions);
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

fn merge_error_info(target: &mut mpx_protocol::ErrorInfo, incoming: &mpx_protocol::ErrorInfo) {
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
    target.truncated_fields.extend(
        incoming
            .truncated_fields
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
        && a.truncated_fields == b.truncated_fields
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

fn assign_step_ids(steps: &mut [Step]) {
    for (idx, step) in steps.iter_mut().enumerate() {
        step.step_id = Some(idx + 1);
    }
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

fn index_steps(
    tid: &str,
    steps: &[Step],
    event_to_step: &mut HashMap<(String, String), usize>,
    action_to_step: &mut HashMap<(String, String), usize>,
) {
    for step in steps {
        let Some(sid) = step.step_id else { continue };
        for eid in &step.event_ids {
            event_to_step.insert((tid.to_owned(), eid.clone()), sid);
        }
        for action in &step.actions {
            action_to_step.insert((tid.to_owned(), action.action_id.clone()), sid);
            for eid in &action.event_ids {
                event_to_step.insert((tid.to_owned(), eid.clone()), sid);
            }
        }
    }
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
        .unwrap_or_else(|| compute_final_metrics(steps, start_time.as_deref(), end_time.as_deref()));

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
        .maybe_error(trunk.and_then(|t| t.error.clone()))
        .maybe_start_time(start_time)
        .maybe_end_time(end_time)
        .maybe_agent(base.agent.clone())
        .environments(base.environments.clone())
        .step_count(steps.len())
        .maybe_first_step_id(steps.first().and_then(|s| s.step_id))
        .final_metrics(final_metrics)
        .tags(base.tags.clone())
        .maybe_notes(base.notes.clone())
        .truncated_fields(base.truncated_fields.clone())
        .extensions(base.extensions.clone())
        .build()
}

fn resolve_lineage_and_compaction(
    trajectories: &mut [TrajectoryWithSteps],
    event_to_step: &HashMap<(String, String), usize>,
    action_to_step: &HashMap<(String, String), usize>,
    moved_event_owner: &HashMap<(String, String), String>,
    moved_action_owner: &HashMap<(String, String), String>,
    pre_step_events: &HashMap<String, HashSet<String>>,
) {
    // Re-parent external trajectories whose `parent_event_id` or `parent_action_id`
    // moved onto a displaced branch (RFC 0004 Phase 1 §3).
    for tws in trajectories.iter_mut() {
        let Some(pid) = tws.trajectory.parent_trajectory_id.clone() else {
            continue;
        };
        if let Some(peid) = &tws.trajectory.parent_event_id
            && !event_to_step.contains_key(&(pid.clone(), peid.clone()))
            && let Some(new_pid) = moved_event_owner.get(&(pid.clone(), peid.clone()))
        {
            tws.trajectory.parent_trajectory_id = Some(new_pid.clone());
        } else if let Some(paid) = &tws.trajectory.parent_action_id
            && !action_to_step.contains_key(&(pid.clone(), paid.clone()))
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
                tws.trajectory.parent_step_id =
                    event_to_step.get(&(pid.clone(), peid.clone())).copied();
            } else if let Some(paid) = &tws.trajectory.parent_action_id {
                tws.trajectory.parent_step_id =
                    action_to_step.get(&(pid.clone(), paid.clone())).copied();
            }
        }

        // Compute ancestor_trajectory_ids and trajectory_depth.
        let mut ancestors = Vec::new();
        let mut cur = tws.trajectory.parent_trajectory_id.as_deref();
        let mut guard = 0;
        while let Some(pid) = cur {
            ancestors.push(pid.to_owned());
            guard += 1;
            if guard > 64 {
                break;
            }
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
                    comp.step_id_start = event_to_step
                        .get(&(tws.trajectory_id.clone(), eid.clone()))
                        .copied()
                        .or_else(|| {
                            pre_events
                                .is_some_and(|s| s.contains(eid))
                                .then_some(1)
                        });
                }
                if comp.step_id_end.is_none()
                    && let Some(eid) = &comp.event_id_end
                {
                    comp.step_id_end = event_to_step
                        .get(&(tws.trajectory_id.clone(), eid.clone()))
                        .copied()
                        .or_else(|| {
                            pre_events
                                .is_some_and(|s| s.contains(eid))
                                .then_some(1)
                        });
                }
            }
        }
    }
}
