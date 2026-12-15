//! Deterministic projection from [`mpx_graph::MessageGraph`] (and optional store enrichment)
//! into an ATIF v2.0 `trajectories` document (`AtifTrajectoriesDocument`).

use std::collections::{BTreeMap, HashMap, HashSet};

use base64::{Engine as _, engine::general_purpose};
use bon::Builder;
use mpx_graph::{
    CallMetrics, CallOutcome, Delegation, Locator, MessageGraph, StepPart, StepSource, Thread,
};
use mpx_protocol::{
    BlobReference, ContentBlock, EnumToken, Extensions, MediaSource as ProtoMediaSource,
    ReasoningSeal, StopReason, Tool, ToolExecutor, Usage,
};
use serde_json::{Map, Value};

use crate::Result;

use super::{
    io::{format_timestamp_ns, parse_timestamp_ns},
    truncate::{OffloadedBlob, TruncationConfig, apply_truncation, offload_bytes},
    wire::{
        Action, AgentMetadata, AtifTrajectoriesDocument, CanonicalAction, CanonicalMultiAction,
        CanonicalSubagent, Citation, CompactionInfo, ContentPart, DocumentManifest, DocumentMeta,
        DocumentType, ExtensionRecord, FinalMetrics, GranularTokenUsage, MediaSource,
        ModelMetadata, OutputContentPart, ReasoningContent, SCHEMA_VERSION, Session, SessionRecord,
        Step, StepMetrics, ToolDefinition, Trajectory, TrajectoryRecord, TrajectoryWithSteps,
    },
};

/// Reverse-DNS namespace used to link ATIF v2.0 records back to MPX boundary evidence.
pub const MPX_EVIDENCE_NAMESPACE: &str = "mpx.evidence";
/// Reverse-DNS namespace for native turn identifiers and turn timing directory.
pub const MPX_TURN_NAMESPACE: &str = "mpx.turn";
use crate::events;
const MPX_CONTEXT_NAMESPACE: &str = "mpx.context";

/// Configuration for projecting MPX graphs into ATIF v2.0.
#[derive(Debug, Clone, PartialEq, Eq, Builder)]
pub struct ProjectOptions {
    /// Emit in-file rewind/retry branches in Delta Mode (`parent_steps_excluded: true`).
    #[builder(default = true)]
    pub delta_mode: bool,
    /// Populate line-1 `meta.manifest` directory previews.
    #[builder(default = true)]
    pub include_manifest: bool,
    /// Attach `mpx.evidence` links (`call_id`, `request_id`, `provenance`) to steps/trajectories.
    #[builder(default = true)]
    pub include_evidence_extensions: bool,
    /// Inline preview truncation and optional blob offloading configuration.
    #[builder(default)]
    pub truncation: TruncationConfig,
    /// Optional RFC 3339 `meta.create_time` override.
    #[builder(into)]
    pub create_time: Option<String>,
}

impl Default for ProjectOptions {
    fn default() -> Self {
        Self::builder().build()
    }
}

/// One captured MPX session ready to be projected into an ATIF v2.0 document.
#[derive(Debug, Clone, Copy)]
pub struct SessionInput<'a> {
    /// Reconstructed message graph for the session.
    pub graph: &'a MessageGraph,

    /// Out-of-band extension records to pass through at EOF.
    pub extensions: &'a [ExtensionRecord],
}

/// Projects one or more MPX sessions into a single ATIF v2.0 `trajectories` document.
///
/// # Errors
/// Returns an error if graph inspection or timestamp formatting fails.
pub fn project_sessions(
    inputs: &[SessionInput<'_>],
    options: &ProjectOptions,
) -> Result<(AtifTrajectoriesDocument, Vec<OffloadedBlob>)> {
    let mut sessions = Vec::new();
    let mut trajectories = Vec::new();
    let mut extensions = Vec::new();
    let mut media_blobs = BTreeMap::<String, OffloadedBlob>::new();
    let mut used_ids = HashSet::<String>::new();

    for input in inputs {
        let projected = project_single_session(input, options, &mut media_blobs, &mut used_ids)?;
        if let Some(session_rec) = projected.session {
            sessions.push(session_rec);
        }
        trajectories.extend(projected.trajectories);
        extensions.extend(input.extensions.iter().cloned());
        projected
            .extensions
            .into_iter()
            .for_each(|e| extensions.push(e));
    }

    let mut doc = AtifTrajectoriesDocument::builder()
        .meta(
            DocumentMeta::builder()
                .schema_version(SCHEMA_VERSION)
                .document_type(DocumentType::Trajectories)
                .maybe_create_time(options.create_time.clone())
                .build(),
        )
        .sessions(sessions)
        .trajectories(trajectories)
        .extensions(extensions)
        .build();

    let mut offloaded = apply_truncation(&mut doc, &options.truncation);
    for blob in media_blobs.into_values() {
        if !offloaded.iter().any(|b| b.digest_hex == blob.digest_hex) {
            offloaded.push(blob);
        }
    }

    if options.include_manifest {
        doc.meta.manifest = Some(build_manifest(&doc.sessions, &doc.trajectories));
    }

    Ok((doc, offloaded))
}

struct ProjectedSession {
    session: Option<SessionRecord>,
    trajectories: Vec<TrajectoryWithSteps>,
    extensions: Vec<ExtensionRecord>,
}

struct ProjectedThread {
    tws: TrajectoryWithSteps,
    /// Per-step originating `call_id` (aligned with `tws.steps`).
    step_call_ids: Vec<Option<String>>,
    /// Per-step, per-action originating reply block index (aligned with `tws.steps[i].actions[j]`).
    action_call_blocks: Vec<Vec<Option<usize>>>,
}

struct PlannedTrajectory<'a> {
    trajectory_id: String,
    thread: Thread<'a>,
    parent_trajectory_id: Option<String>,
    parent_reason: Option<String>,
    parent_action_id: Option<String>,
    parent_step_id: Option<usize>,
    ancestor_trajectory_ids: Vec<String>,
    trajectory_depth: usize,
    is_sibling_branch: bool,
}

#[allow(clippy::too_many_lines)]
fn project_single_session(
    input: &SessionInput<'_>,
    options: &ProjectOptions,
    media_blobs: &mut BTreeMap<String, OffloadedBlob>,
    used_ids: &mut HashSet<String>,
) -> Result<ProjectedSession> {
    let session_id_str = input.graph.session();
    let session_id = (!session_id_str.is_empty()).then(|| session_id_str.to_owned());

    let tips: Vec<Thread<'_>> = input.graph.tips().collect();
    if tips.is_empty() {
        return Ok(ProjectedSession {
            session: None,
            trajectories: Vec::new(),
            extensions: Vec::new(),
        });
    }

    // Group tips by logical thread key (thread ID if known, else root call ID).
    // Tips from `graph.tips()` / `thread.tips()` are ordered newest-first; tip 0 is trunk.
    let mut thread_groups: Vec<(String, Vec<Thread<'_>>)> = Vec::new();
    let mut group_index: HashMap<String, usize> = HashMap::new();
    for tip in &tips {
        let key = tip
            .id()
            .map_or_else(|| tip.root().id.to_owned(), str::to_owned);
        if let Some(&idx) = group_index.get(&key) {
            thread_groups[idx].1.push(*tip);
        } else {
            let idx = thread_groups.len();
            group_index.insert(key.clone(), idx);
            thread_groups.push((key, vec![*tip]));
        }
    }

    // Sort thread groups topologically by delegation depth (roots first, then children).
    thread_groups.sort_by_key(|(_, group)| {
        let head = group[0];
        let depth = delegation_depth(head);
        let is_main_rank = usize::from(!head.is_main());
        (depth, is_main_rank)
    });

    // Map thread key -> trunk trajectory_id.
    let mut trunk_id_by_thread: HashMap<String, String> = HashMap::new();
    let mut plans: Vec<PlannedTrajectory<'_>> = Vec::new();

    for (thread_key, group) in &thread_groups {
        let trunk = group[0];
        let trunk_id = allocate_unique_id(trunk.id().unwrap_or_else(|| trunk.tip()), used_ids);
        trunk_id_by_thread.insert(thread_key.clone(), trunk_id.clone());

        let (parent_traj_id, parent_reason, ancestor_ids, depth) =
            if let Some(Delegation { parent, .. }) = trunk.delegation() {
                let parent_key = parent
                    .id()
                    .map_or_else(|| parent.root().id.to_owned(), str::to_owned);
                let parent_id = trunk_id_by_thread
                    .get(&parent_key)
                    .cloned()
                    .unwrap_or_else(|| parent.id().unwrap_or_else(|| parent.tip()).to_owned());
                let mut ancestors = collect_ancestors(parent, &trunk_id_by_thread);
                ancestors.push(parent_id.clone());
                let d = ancestors.len();
                (Some(parent_id), Some("subagent".to_owned()), ancestors, d)
            } else {
                (None, None, Vec::new(), 0)
            };

        plans.push(PlannedTrajectory {
            trajectory_id: trunk_id.clone(),
            thread: trunk,
            parent_trajectory_id: parent_traj_id,
            parent_reason,
            parent_action_id: None,
            parent_step_id: None,
            ancestor_trajectory_ids: ancestor_ids.clone(),
            trajectory_depth: depth,
            is_sibling_branch: false,
        });

        // Secondary tips of the same thread are rewind/retry branches of the trunk;
        // their final `trajectory_id` is assigned once `retry` vs `rewind` is classified.
        for &alt_tip in group.iter().skip(1) {
            let mut branch_ancestors = ancestor_ids.clone();
            branch_ancestors.push(trunk_id.clone());
            plans.push(PlannedTrajectory {
                trajectory_id: String::new(),
                thread: alt_tip,
                parent_trajectory_id: Some(trunk_id.clone()),
                parent_reason: Some("rewind".to_owned()),
                parent_action_id: None,
                parent_step_id: None,
                ancestor_trajectory_ids: branch_ancestors,
                trajectory_depth: depth + 1,
                is_sibling_branch: true,
            });
        }
    }

    // Project each planned trajectory.
    let mut projected: Vec<ProjectedThread> = Vec::with_capacity(plans.len());
    let mut index_by_id: HashMap<String, usize> = HashMap::new();
    let mut branch_counters: HashMap<(String, String), usize> = HashMap::new();

    for mut plan in plans {
        let mut entry = project_thread_to_v2(
            plan.thread,
            &plan.trajectory_id,
            session_id.as_deref(),
            input.graph,
            options,
            media_blobs,
        )?;

        // For secondary tips (rewind/retry), compute divergence point against parent trunk.
        if plan.is_sibling_branch
            && let Some(parent_id) = &plan.parent_trajectory_id
            && let Some(&parent_idx) = index_by_id.get(parent_id)
        {
            let shared_prefix = common_step_prefix(&projected[parent_idx], &entry);
            let diverged_tail = entry.tws.steps.len().saturating_sub(shared_prefix);
            let reason = if diverged_tail == 1
                && entry
                    .tws
                    .steps
                    .get(shared_prefix)
                    .is_some_and(|s| s.source == "agent")
            {
                "retry"
            } else {
                "rewind"
            };
            plan.parent_reason = Some(reason.to_owned());
            let counter = branch_counters
                .entry((parent_id.clone(), reason.to_owned()))
                .or_insert(0);
            *counter += 1;
            plan.trajectory_id =
                allocate_unique_id(&format!("{parent_id}#{reason}-{counter}"), used_ids);
            entry.tws.trajectory_id.clone_from(&plan.trajectory_id);

            if shared_prefix > 0 {
                plan.parent_step_id = Some(shared_prefix);
            }

            if options.delta_mode && shared_prefix > 0 {
                entry.tws.steps.drain(..shared_prefix);
                entry.step_call_ids.drain(..shared_prefix);
                entry.action_call_blocks.drain(..shared_prefix);
                entry.tws.trajectory.parent_steps_excluded = Some(true);
                prune_turn_directory(&mut entry.tws);
            } else {
                for step in entry.tws.steps.iter_mut().take(shared_prefix) {
                    step.original_trajectory_id = Some(parent_id.clone());
                    step.original_trajectory_reason = Some(reason.to_owned());
                }
            }
        }

        // For delegated subagents, resolve launch action & step in parent trajectory.
        if !plan.is_sibling_branch
            && plan.parent_reason.as_deref() == Some("subagent")
            && let Some(parent_id) = &plan.parent_trajectory_id
            && let Some(&parent_idx) = index_by_id.get(parent_id)
            && let Some(delegation) = plan.thread.delegation()
            && let Some((parent_step_id, action_id)) = resolve_delegation_anchor(
                &mut projected[parent_idx],
                delegation.launches,
                &plan.trajectory_id,
            )
        {
            plan.parent_step_id = Some(parent_step_id);
            plan.parent_action_id = action_id;
        }

        entry
            .tws
            .trajectory
            .parent_trajectory_id
            .clone_from(&plan.parent_trajectory_id);
        entry
            .tws
            .trajectory
            .parent_reason
            .clone_from(&plan.parent_reason);
        entry
            .tws
            .trajectory
            .parent_action_id
            .clone_from(&plan.parent_action_id);
        entry.tws.trajectory.parent_step_id = plan.parent_step_id;
        entry.tws.trajectory.ancestor_trajectory_ids = Some(plan.ancestor_trajectory_ids);
        entry.tws.trajectory.trajectory_depth = Some(plan.trajectory_depth);

        // Recompute derived trajectory bounds/counts/metrics after Delta trimming.
        finalize_trajectory_rollups(&mut entry.tws);

        if let Some(parent_id) = &plan.parent_trajectory_id
            && let Some(&parent_idx) = index_by_id.get(parent_id)
        {
            projected[parent_idx]
                .tws
                .trajectory
                .child_trajectory_ids
                .push(plan.trajectory_id.clone());
        }

        let idx = projected.len();
        index_by_id.insert(plan.trajectory_id, idx);
        projected.push(entry);
    }

    let session_record = session_id.map(|sid| {
        build_session_record(
            &sid,
            projected
                .iter()
                .map(|p| (&p.tws, p.step_call_ids.as_slice())),
        )
    });
    let trajectories: Vec<TrajectoryWithSteps> = projected.into_iter().map(|p| p.tws).collect();

    Ok(ProjectedSession {
        session: session_record,
        trajectories,
        extensions: Vec::new(),
    })
}

#[allow(clippy::too_many_lines)]
fn project_thread_to_v2(
    thread: Thread<'_>,
    trajectory_id: &str,
    session_id: Option<&str>,
    graph: &MessageGraph,
    options: &ProjectOptions,
    media_blobs: &mut BTreeMap<String, OffloadedBlob>,
) -> Result<ProjectedThread> {
    let enrichment = graph.call_metrics();
    let calls = thread.calls();
    let call_by_id: HashMap<&str, mpx_graph::ThreadCall<'_>> =
        calls.iter().map(|c| (c.id, *c)).collect();

    // Collect harness/agent metadata and MCP-aligned tool definitions across the thread.
    let mut agent_name: Option<String> = None;
    let mut agent_version: Option<String> = None;
    let mut default_model_name: Option<String> = None;
    let mut default_provider: Option<String> = None;
    let mut tools_by_name: BTreeMap<String, ToolDefinition> = BTreeMap::new();

    for call in &calls {
        let record = call.record();
        if let Some(ua) = record.user_agent.as_deref()
            && let Some((name, version)) = parse_user_agent(ua)
        {
            agent_name = Some(name.to_owned());
            agent_version = Some(version.to_owned());
        }
        if default_provider.is_none()
            && let Some(enrich) = enrichment.get(call.id)
        {
            default_provider.clone_from(&enrich.provider);
        }
        for tool in &record.request.tools {
            if let Some(def) = project_tool_definition(tool) {
                tools_by_name.insert(def.name.clone(), def);
            }
        }
    }

    let ir_steps = thread.steps();
    let mut steps = Vec::with_capacity(ir_steps.len());
    let mut step_call_ids = Vec::with_capacity(ir_steps.len());
    let mut action_call_blocks = Vec::with_capacity(ir_steps.len());
    let mut context_start = 1;

    for ir_step in ir_steps {
        let call = ir_step
            .call_id
            .as_deref()
            .and_then(|id| call_by_id.get(id).copied());
        let enrich = ir_step.call_id.as_deref().and_then(|id| enrichment.get(id));

        if default_model_name.is_none() && ir_step.model.is_some() {
            default_model_name.clone_from(&ir_step.model);
        }

        // Also capture tools dynamically discovered in tool results.
        for part in &ir_step.content {
            if let StepPart::Block(ContentBlock::ToolResult {
                discovered_tools: Some(discovered),
                ..
            }) = part
            {
                for tool in discovered {
                    if let Some(def) = project_tool_definition(tool) {
                        tools_by_name.insert(def.name.clone(), def);
                    }
                }
            }
        }

        let start_time = ir_step
            .start_time_ns
            .filter(|&ns| ns != 0)
            .or_else(|| enrich.and_then(|e| e.started_at_ns).filter(|&ns| ns != 0))
            .map(format_timestamp_ns)
            .transpose()?;
        let end_time = ir_step
            .end_time_ns
            .filter(|&ns| ns != 0)
            .or_else(|| enrich.and_then(|e| e.observed_at_ns).filter(|&ns| ns != 0))
            .map(format_timestamp_ns)
            .transpose()?
            .or_else(|| start_time.clone());

        let mut content = Vec::new();
        for part in &ir_step.content {
            match part {
                StepPart::ActionRef { action_id } => {
                    content.push(ContentPart::action(action_id.clone()));
                }
                StepPart::Block(block) => {
                    if let Some(cp) =
                        project_content_block(block, options.truncation.offload_blobs, media_blobs)
                    {
                        content.push(cp);
                    }
                }
                _ => {}
            }
        }

        let mut actions = Vec::with_capacity(ir_step.actions.len());
        let mut step_action_blocks = Vec::with_capacity(ir_step.actions.len());
        for ir_act in &ir_step.actions {
            step_action_blocks.push(match ir_act.call_locator {
                Some(Locator::Reply { block, .. }) => block,
                _ => None,
            });
            let args = match ir_act.arguments.value() {
                Ok(Value::Object(map)) => Some(map),
                _ if !ir_act.arguments.as_str().is_empty() => {
                    let mut map = Map::new();
                    map.insert(
                        "input".to_owned(),
                        Value::String(ir_act.arguments.as_str().to_owned()),
                    );
                    Some(map)
                }
                _ => None,
            };
            let output: Vec<OutputContentPart> = ir_act
                .output
                .iter()
                .filter_map(|b| {
                    project_output_block(b, options.truncation.offload_blobs, media_blobs)
                })
                .collect();

            let mut act_ext = ir_act.extensions.clone();
            if let Some(Locator::Reply {
                call,
                block: Some(block),
            }) = &ir_act.call_locator
                && let Some(data) = events::payload(graph.events_for_reply_block(call, *block))
            {
                events::extensions::insert(&mut act_ext, data);
            }
            if options.include_evidence_extensions {
                let mut ev = Map::new();
                ev.insert(
                    "provenance".to_owned(),
                    Value::String("observed".to_owned()),
                );
                if let Some(loc) = &ir_act.call_locator
                    && let Ok(v) = serde_json::to_value(loc)
                {
                    ev.insert("call_locator".to_owned(), v);
                }
                if let Some(loc) = &ir_act.result_locator
                    && let Ok(v) = serde_json::to_value(loc)
                {
                    ev.insert("result_locator".to_owned(), v);
                }
                act_ext.insert_namespace(MPX_EVIDENCE_NAMESPACE, ev);
            }

            actions.push(
                Action::builder()
                    .action_id(ir_act.action_id.clone())
                    .action_type("tool")
                    .executor(executor_str(ir_act.executor))
                    .maybe_start_time(
                        ir_act
                            .start_time_ns
                            .filter(|&ns| ns != 0)
                            .map(format_timestamp_ns)
                            .transpose()?,
                    )
                    .maybe_end_time(
                        ir_act
                            .end_time_ns
                            .filter(|&ns| ns != 0)
                            .map(format_timestamp_ns)
                            .transpose()?,
                    )
                    .maybe_approval(ir_act.approval.as_ref().map(project_approval).transpose()?)
                    .maybe_metrics(action_metrics(ir_act))
                    .maybe_errored(ir_act.errored)
                    .name(ir_act.name.clone())
                    .maybe_arguments(args)
                    .output(output)
                    .extensions(act_ext)
                    .build(),
            );
        }

        let citations: Vec<Citation> = ir_step
            .citations
            .iter()
            .map(|c| {
                Citation::builder()
                    .maybe_uri(c.uri.clone())
                    .maybe_title(c.title.clone())
                    .maybe_cited_text(c.cited_text.clone())
                    .extensions(c.extensions.clone())
                    .build()
            })
            .collect();

        let compaction = ir_step.compaction.as_ref().map(|c| {
            let range_end = (context_start < ir_step.step_id).then_some(ir_step.step_id - 1);
            let range_start = range_end.map(|_| context_start);
            context_start = ir_step.step_id + 1;
            CompactionInfo::builder()
                .boundary("replace")
                .maybe_step_id_start(range_start)
                .maybe_step_id_end(range_end)
                .maybe_summary(extract_compaction_summary(call, &c.summary))
                .build()
        });

        let response = call.and_then(|c| match &c.record().outcome {
            CallOutcome::Complete { response, .. } => Some(response),
            CallOutcome::Interrupted {
                partial: Some(partial),
                ..
            } => Some(partial),
            _ => None,
        });

        // The resumed call supplies the marker's evidence and its reply owns the usage.
        let metrics = if compaction.is_some() {
            None
        } else {
            build_step_metrics(ir_step.usage.as_ref(), response, enrich)
        };

        let model_override = build_step_model(
            ir_step.model.as_deref(),
            default_model_name.as_deref(),
            call,
            enrich,
        );

        let mut step_ext = ir_step.extensions.clone();
        if ir_step.source == StepSource::Agent && call.is_none() {
            step_ext.insert_namespace(
                MPX_CONTEXT_NAMESPACE,
                Map::from_iter([("is_copied_context".to_owned(), Value::Bool(true))]),
            );
        }
        if let Some(turn_id) = &ir_step.turn_id {
            step_ext.insert_namespace(
                MPX_TURN_NAMESPACE,
                Map::from_iter([("id".to_owned(), Value::String(turn_id.clone()))]),
            );
        }
        if ir_step.source == StepSource::Agent
            && let Some(call) = ir_step.call_id.as_deref()
            && let Some(data) = events::payload(graph.events_for_call(call))
        {
            events::extensions::insert(&mut step_ext, data);
        }
        if options.include_evidence_extensions {
            let mut ev = Map::new();
            if let Some(cid) = &ir_step.call_id {
                ev.insert("call_id".to_owned(), Value::String(cid.clone()));
            }
            if let Some(rid) = enrich.and_then(|e| e.request_id.as_ref()) {
                ev.insert("request_id".to_owned(), Value::String(rid.clone()));
            }
            ev.insert(
                "provenance".to_owned(),
                Value::String("observed".to_owned()),
            );
            step_ext.insert_namespace(MPX_EVIDENCE_NAMESPACE, ev);
        }

        let stop_reason = ir_step
            .stop_reason
            .as_ref()
            .map(map_stop_reason)
            .or_else(|| {
                (ir_step.source == StepSource::Agent && !actions.is_empty())
                    .then(|| "tools".to_owned())
            });

        step_call_ids.push(ir_step.call_id.clone());
        action_call_blocks.push(step_action_blocks);
        steps.push(
            Step::builder()
                .step_id(ir_step.step_id)
                .source(match ir_step.source {
                    StepSource::User => "user",
                    StepSource::Agent => "agent",
                    StepSource::System | _ => "system",
                })
                .maybe_start_time(start_time)
                .maybe_end_time(end_time)
                .maybe_model(model_override)
                .maybe_compaction(compaction)
                .content(content)
                .actions(actions)
                .citations(citations)
                .maybe_stop_reason(stop_reason)
                .maybe_metrics(metrics)
                .extensions(step_ext)
                .build(),
        );
    }

    let model_meta = (default_model_name.is_some() || default_provider.is_some()).then(|| {
        ModelMetadata::builder()
            .maybe_name(default_model_name)
            .maybe_provider(default_provider)
            .build()
    });

    let agent = AgentMetadata::builder()
        .name(agent_name.unwrap_or_else(|| "unknown".to_owned()))
        .maybe_version(agent_version)
        .maybe_model(model_meta)
        .tools(tools_by_name.into_values().collect())
        .build();

    let status = derive_trajectory_status(&steps);
    let mut traj_ext = Extensions::new();
    let mut directory = Map::new();
    for step in &steps {
        if let Some(id) = step
            .extensions
            .namespace(MPX_TURN_NAMESPACE)
            .and_then(|m| m.get("id"))
            .and_then(Value::as_str)
            && !directory.contains_key(id)
        {
            let timing = thread.turn_timing(id).unwrap_or_default();
            let mut data = Map::new();
            if let Some(ns) = timing.start_ns.filter(|&ns| ns != 0) {
                data.insert("start_time".into(), format_timestamp_ns(ns)?.into());
            }
            if let Some(ns) = timing.end_ns.filter(|&ns| ns != 0) {
                data.insert("end_time".into(), format_timestamp_ns(ns)?.into());
            }
            directory.insert(id.into(), Value::Object(data));
        }
    }
    if !directory.is_empty() {
        traj_ext.insert_namespace(
            MPX_TURN_NAMESPACE,
            Map::from_iter([("turns".into(), Value::Object(directory))]),
        );
    }
    if options.include_evidence_extensions {
        let mut ev = Map::new();
        ev.insert(
            "tip_call_id".to_owned(),
            Value::String(thread.tip().to_owned()),
        );
        if let Some(tid) = thread.id() {
            ev.insert("thread_id".to_owned(), Value::String(tid.to_owned()));
        }
        traj_ext.insert_namespace(MPX_EVIDENCE_NAMESPACE, ev);
    }

    let trajectory = Trajectory::builder()
        .maybe_title(thread.label())
        .status(status)
        .agent(agent)
        .extensions(traj_ext)
        .build();

    let mut tws = TrajectoryWithSteps::builder()
        .maybe_session_id(session_id.map(str::to_owned))
        .trajectory_id(trajectory_id.to_owned())
        .trajectory(trajectory)
        .steps(steps)
        .build();

    finalize_trajectory_rollups(&mut tws);
    Ok(ProjectedThread {
        tws,
        step_call_ids,
        action_call_blocks,
    })
}

/// Computes derived `step_count`, `first_step_id`, `start_time`, `end_time`, and `final_metrics`
/// strictly over the trajectory's current serialized `steps`.
pub(crate) fn finalize_trajectory_rollups(tws: &mut TrajectoryWithSteps) {
    tws.trajectory.step_count = Some(tws.steps.len());
    tws.trajectory.first_step_id = tws.steps.first().and_then(|s| s.step_id);

    let (start_time, end_time) = compute_step_time_bounds(&tws.steps);
    tws.trajectory.start_time = start_time;
    tws.trajectory.end_time = end_time;

    tws.trajectory.final_metrics = Some(compute_final_metrics(
        &tws.steps,
        tws.trajectory.start_time.as_deref(),
        tws.trajectory.end_time.as_deref(),
    ));
}

/// Computes a `SessionRecord` by rolling up native steps (`original_trajectory_id == None`)
/// across all trajectories matching `session_id`.
pub(crate) fn build_session_record<'a>(
    session_id: &str,
    trajectories: impl Iterator<Item = (&'a TrajectoryWithSteps, &'a [Option<String>])>,
) -> SessionRecord {
    let mut earliest: Option<(i128, String)> = None;
    let mut latest: Option<(i128, String)> = None;
    let mut native_steps = Vec::new();
    let mut seen_calls = HashSet::new();

    for (tws, call_ids) in trajectories {
        if tws.session_id.as_deref() != Some(session_id) {
            continue;
        }
        if let Some(st) = &tws.trajectory.start_time {
            update_earliest(&mut earliest, st);
        }
        if let Some(et) = &tws.trajectory.end_time {
            update_latest(&mut latest, et);
        }
        for (index, step) in tws.steps.iter().enumerate() {
            if step.original_trajectory_id.is_some() {
                continue;
            }
            let call_id = call_ids.get(index).and_then(Option::as_deref).or_else(|| {
                step.extensions
                    .namespace(MPX_EVIDENCE_NAMESPACE)?
                    .get("call_id")?
                    .as_str()
            });
            // Alternate tool results can require two projections of the same model call.
            let count_call =
                step.source != "agent" || call_id.is_none_or(|id| seen_calls.insert(id));
            native_steps.push((step, count_call));
        }
    }

    let start_time = earliest.map(|(_, s)| s);
    let end_time = latest.map(|(_, s)| s);
    let final_metrics = roll_up_steps(native_steps, start_time.as_deref(), end_time.as_deref());

    SessionRecord::builder()
        .session_id(session_id.to_owned())
        .session(
            Session::builder()
                .maybe_start_time(start_time)
                .maybe_end_time(end_time)
                .final_metrics(final_metrics)
                .build(),
        )
        .build()
}

/// Computes `FinalMetrics` over `steps` obeying RFC 0004's inclusive token, `total_llm_calls`,
/// all-or-nothing `total_cost_usd`, and uniform `cost_source` rollup rules.
#[must_use]
pub(crate) fn compute_final_metrics(
    steps: &[Step],
    start_time: Option<&str>,
    end_time: Option<&str>,
) -> FinalMetrics {
    roll_up_steps(steps.iter().map(|step| (step, true)), start_time, end_time)
}

fn roll_up_steps<'a>(
    steps: impl IntoIterator<Item = (&'a Step, bool)>,
    start_time: Option<&str>,
    end_time: Option<&str>,
) -> FinalMetrics {
    let mut total_input: Option<u64> = None;
    let mut total_output: Option<u64> = None;
    let mut total_cache_read: Option<u64> = None;
    let mut total_cache_write: Option<u64> = None;
    let mut total_reasoning: Option<u64> = None;

    let mut total_llm_calls: u64 = 0;
    let mut cost_sum: f64 = 0.0;
    let mut cost_complete = true;
    let mut has_any_cost = false;
    let mut uniform_cost_source = UniformCostSource::Unset;

    let mut total_steps = 0_u64;
    for (step, count_call) in steps {
        total_steps = total_steps.saturating_add(1);
        if count_call {
            let step_calls = count_step_llm_calls(step);
            total_llm_calls = total_llm_calls.saturating_add(step_calls);
            if let Some(m) = &step.metrics {
                accumulate_step_metrics(
                    m,
                    true,
                    &mut total_input,
                    &mut total_output,
                    &mut total_cache_read,
                    &mut total_cache_write,
                    &mut total_reasoning,
                    &mut cost_sum,
                    &mut cost_complete,
                    &mut has_any_cost,
                    &mut uniform_cost_source,
                );
            } else if step_calls > 0 {
                cost_complete = false;
            }
        }
        for action in &step.actions {
            if let Some(m) = &action.metrics
                && action_is_llm_call(action, m)
            {
                total_llm_calls = total_llm_calls.saturating_add(1);
                accumulate_step_metrics(
                    m,
                    true,
                    &mut total_input,
                    &mut total_output,
                    &mut total_cache_read,
                    &mut total_cache_write,
                    &mut total_reasoning,
                    &mut cost_sum,
                    &mut cost_complete,
                    &mut has_any_cost,
                    &mut uniform_cost_source,
                );
            }
        }
    }

    // RFC 0004 inclusive token invariant: cache_read/cache_write require total_input_tokens;
    // reasoning requires total_output_tokens.
    if total_input.is_none() {
        total_cache_read = None;
        total_cache_write = None;
    }
    if total_output.is_none() {
        total_reasoning = None;
    }

    let total_cost_usd = (cost_complete && has_any_cost).then_some(cost_sum);
    let cost_source = total_cost_usd.and_then(|_| uniform_cost_source.into_option());

    #[allow(clippy::cast_precision_loss)]
    let total_duration_ms = match (start_time, end_time) {
        (Some(s), Some(e)) => match (parse_timestamp_ns(s), parse_timestamp_ns(e)) {
            (Some(sn), Some(en)) if en >= sn => Some(((en - sn) as f64) / 1_000_000.0),
            _ => None,
        },
        _ => None,
    };

    FinalMetrics::builder()
        .maybe_total_input_tokens(total_input)
        .maybe_total_output_tokens(total_output)
        .maybe_total_cache_read_tokens(total_cache_read)
        .maybe_total_cache_write_tokens(total_cache_write)
        .maybe_total_reasoning_tokens(total_reasoning)
        .maybe_total_cost_usd(total_cost_usd)
        .maybe_cost_source(cost_source)
        .total_steps(total_steps)
        .total_llm_calls(total_llm_calls)
        .maybe_total_duration_ms(total_duration_ms)
        .build()
}

enum UniformCostSource {
    Unset,
    Uniform(String),
    Mixed,
}

impl UniformCostSource {
    fn observe(&mut self, src: &str) {
        match self {
            Self::Unset => *self = Self::Uniform(src.to_owned()),
            Self::Uniform(existing) if existing == src => {}
            Self::Uniform(_) | Self::Mixed => *self = Self::Mixed,
        }
    }

    fn into_option(self) -> Option<String> {
        match self {
            Self::Uniform(s) => Some(s),
            Self::Unset | Self::Mixed => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_step_metrics(
    m: &StepMetrics,
    is_counted: bool,
    total_input: &mut Option<u64>,
    total_output: &mut Option<u64>,
    total_cache_read: &mut Option<u64>,
    total_cache_write: &mut Option<u64>,
    total_reasoning: &mut Option<u64>,
    cost_sum: &mut f64,
    cost_complete: &mut bool,
    has_any_cost: &mut bool,
    uniform_cost_source: &mut UniformCostSource,
) {
    if let Some(v) = m.input_tokens {
        *total_input = Some(total_input.unwrap_or(0).saturating_add(v));
    }
    if let Some(v) = m.output_tokens {
        *total_output = Some(total_output.unwrap_or(0).saturating_add(v));
    }
    if let Some(v) = m.cache_read_tokens {
        *total_cache_read = Some(total_cache_read.unwrap_or(0).saturating_add(v));
    }
    if let Some(v) = m.cache_write_tokens {
        *total_cache_write = Some(total_cache_write.unwrap_or(0).saturating_add(v));
    }
    if let Some(v) = m.reasoning_tokens {
        *total_reasoning = Some(total_reasoning.unwrap_or(0).saturating_add(v));
    }
    if let Some(cost) = m.cost_usd.filter(|c| c.is_finite()) {
        *cost_sum += cost;
        *has_any_cost = true;
        if let Some(src) = &m.cost_source {
            uniform_cost_source.observe(src);
        }
    } else if is_counted {
        *cost_complete = false;
    }
}

fn count_step_llm_calls(step: &Step) -> u64 {
    if is_copied_context(step) {
        return 0;
    }
    if let Some(v1) = step.extensions.namespace("com.harborframework.v1")
        && let Some(count) = v1.get("llm_call_count").and_then(Value::as_u64)
    {
        return count;
    }
    if step.metrics.is_some() {
        return 1;
    }
    if step.source == "agent" {
        let has_non_action_content = step
            .content
            .iter()
            .any(|p| p.part_type.as_deref() != Some("action") && p.action_id.is_none());
        if has_non_action_content || step.stop_reason.is_some() {
            return 1;
        }
    }
    0
}

fn is_copied_context(step: &Step) -> bool {
    step.extensions
        .namespace(MPX_CONTEXT_NAMESPACE)
        .and_then(|fields| fields.get("is_copied_context"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Derives `Trajectory.status` from the last step's `stop_reason` per RFC 0004 Phase 3 Rule 6.
#[must_use]
pub(crate) fn derive_trajectory_status(steps: &[Step]) -> String {
    let Some(last) = steps.last() else {
        return "running".to_owned();
    };
    if last.source != "agent" {
        return "running".to_owned();
    }
    match last.stop_reason.as_deref() {
        Some("completed") => "completed",
        Some("cancelled") => "cancelled",
        Some("context_limit") => "context_limit",
        Some("max_tokens" | "errored" | "timed_out" | "refused") => "failed",
        _ => "running",
    }
    .to_owned()
}

/// Builds lightweight `meta.manifest` previews (omitting heavy catalogs per RFC 0004).
#[must_use]
pub(crate) fn build_manifest(
    sessions: &[SessionRecord],
    trajectories: &[TrajectoryWithSteps],
) -> DocumentManifest {
    let manifest_trajs = trajectories
        .iter()
        .map(|tws| {
            let light_agent = tws.trajectory.agent.as_ref().map(|a| {
                AgentMetadata::builder()
                    .maybe_name(a.name.clone())
                    .maybe_role(a.role.clone())
                    .maybe_model(a.model.as_ref().and_then(|m| {
                        m.name
                            .as_ref()
                            .map(|name| ModelMetadata::builder().name(name.clone()).build())
                    }))
                    .build()
            });
            TrajectoryRecord::builder()
                .maybe_session_id(tws.session_id.clone())
                .trajectory_id(tws.trajectory_id.clone())
                .trajectory(
                    Trajectory::builder()
                        .maybe_parent_trajectory_id(tws.trajectory.parent_trajectory_id.clone())
                        .maybe_parent_reason(tws.trajectory.parent_reason.clone())
                        .maybe_parent_event_id(tws.trajectory.parent_event_id.clone())
                        .maybe_parent_action_id(tws.trajectory.parent_action_id.clone())
                        .maybe_parent_step_id(tws.trajectory.parent_step_id)
                        .maybe_parent_steps_excluded(tws.trajectory.parent_steps_excluded)
                        .maybe_ancestor_trajectory_ids(
                            tws.trajectory.ancestor_trajectory_ids.clone(),
                        )
                        .child_trajectory_ids(tws.trajectory.child_trajectory_ids.clone())
                        .maybe_trajectory_depth(tws.trajectory.trajectory_depth)
                        .maybe_title(tws.trajectory.title.clone())
                        .maybe_status(tws.trajectory.status.clone())
                        .maybe_agent(light_agent)
                        .maybe_step_count(tws.trajectory.step_count)
                        .maybe_first_step_id(tws.trajectory.first_step_id)
                        .maybe_start_time(tws.trajectory.start_time.clone())
                        .maybe_end_time(tws.trajectory.end_time.clone())
                        .maybe_final_metrics(tws.trajectory.final_metrics.clone())
                        .tags(tws.trajectory.tags.clone())
                        .build(),
                )
                .build()
        })
        .collect();

    DocumentManifest::builder()
        .sessions(sessions.to_vec())
        .trajectories(manifest_trajs)
        .build()
}

pub(crate) fn compute_step_time_bounds(steps: &[Step]) -> (Option<String>, Option<String>) {
    let mut earliest: Option<(i128, String)> = None;
    let mut latest: Option<(i128, String)> = None;
    for step in steps {
        if let Some(st) = &step.start_time {
            update_earliest(&mut earliest, st);
            update_latest(&mut latest, st);
        }
        if let Some(et) = &step.end_time {
            update_earliest(&mut earliest, et);
            update_latest(&mut latest, et);
        }
        for action in &step.actions {
            if let Some(st) = &action.start_time {
                update_earliest(&mut earliest, st);
                update_latest(&mut latest, st);
            }
            if let Some(et) = &action.end_time {
                update_earliest(&mut earliest, et);
                update_latest(&mut latest, et);
            }
        }
    }
    (earliest.map(|(_, s)| s), latest.map(|(_, s)| s))
}

pub(crate) fn update_earliest(slot: &mut Option<(i128, String)>, ts: &str) {
    let Some(ns) = parse_timestamp_ns(ts) else {
        if slot.is_none() {
            *slot = Some((i128::MAX, ts.to_owned()));
        }
        return;
    };
    if slot.as_ref().is_none_or(|(cur, _)| ns < *cur) {
        *slot = Some((ns, ts.to_owned()));
    }
}

pub(crate) fn update_latest(slot: &mut Option<(i128, String)>, ts: &str) {
    let Some(ns) = parse_timestamp_ns(ts) else {
        if slot.is_none() {
            *slot = Some((i128::MIN, ts.to_owned()));
        }
        return;
    };
    if slot.as_ref().is_none_or(|(cur, _)| ns > *cur) {
        *slot = Some((ns, ts.to_owned()));
    }
}

pub(crate) fn build_step_metrics(
    usage: Option<&Usage>,
    response: Option<&mpx_protocol::ModelResponse>,
    enrich: Option<&CallMetrics>,
) -> Option<StepMetrics> {
    let mut m = StepMetrics::default();
    if let Some(u) = usage {
        if u.input_tokens.is_some() {
            m.input_tokens = Some(u.prompt_tokens());
            m.cache_read_tokens = u.cached_input_tokens;
            if !u.cache_writes.is_empty() {
                m.cache_write_tokens = Some(u.cache_write_tokens());
            }
        }
        if let Some(out) = u.output_tokens {
            m.output_tokens = Some(out);
            m.reasoning_tokens = u.reasoning_tokens;
        }
        m.granular = u
            .granular
            .iter()
            .map(|g| {
                GranularTokenUsage::builder()
                    .maybe_model_name(g.model_name.clone())
                    .maybe_modality(g.modality.as_ref().map(|m| m.text().to_owned()))
                    .maybe_input_tokens(g.input_tokens)
                    .maybe_output_tokens(g.output_tokens)
                    .maybe_cache_read_tokens(g.cache_read_tokens)
                    .maybe_cache_write_tokens(g.cache_write_tokens)
                    .maybe_reasoning_tokens(g.reasoning_tokens)
                    .build()
            })
            .collect();
    }
    if let Some(resp) = response
        && !resp.id.is_empty()
    {
        m.response_id = Some(resp.id.clone());
    }
    if let Some(e) = enrich {
        m.cost_usd = e.cost_usd.filter(|c| c.is_finite());
        if m.cost_usd.is_some() {
            m.cost_source.clone_from(&e.cost_source);
        }
        m.retry_count = e.retry_count.filter(|&r| r > 0);
        #[allow(clippy::cast_precision_loss)]
        {
            m.time_to_first_token_ms = e.time_to_first_token_ns.map(|ns| (ns as f64) / 1_000_000.0);
            m.duration_ms = e.duration_ns.map(|ns| (ns as f64) / 1_000_000.0);
        }
    }
    (!m.is_empty()).then_some(m)
}

fn build_step_model(
    step_model: Option<&str>,
    default_model: Option<&str>,
    call: Option<mpx_graph::ThreadCall<'_>>,
    enrich: Option<&CallMetrics>,
) -> Option<ModelMetadata> {
    let different_model = step_model.filter(|m| Some(*m) != default_model);
    let reasoning = call.and_then(|c| c.record().request.reasoning.as_ref());
    let effort = reasoning
        .and_then(|r| r.effort.as_ref())
        .map(|e| e.text().to_owned());

    if different_model.is_none() && effort.is_none() {
        return None;
    }
    Some(
        ModelMetadata::builder()
            .maybe_name(different_model.map(str::to_owned))
            .maybe_provider(enrich.and_then(|e| e.provider.clone()))
            .maybe_reasoning_effort(effort)
            .build(),
    )
}

pub(crate) fn project_tool_definition(tool: &Tool) -> Option<ToolDefinition> {
    let wrapped = tool.custom_as_function();
    let Tool::Function {
        name,
        description,
        parameters,
        metadata,
        extensions,
        ..
    } = wrapped.as_ref().unwrap_or(tool)
    else {
        return None;
    };
    let input_schema = parameters.as_object().cloned();
    let meta = metadata.as_deref();
    Some(
        ToolDefinition::builder()
            .name(name.clone())
            .maybe_title(meta.and_then(|m| m.title.clone()))
            .maybe_description(description.clone())
            .maybe_input_schema(input_schema)
            .maybe_output_schema(meta.and_then(|m| m.output_schema.as_ref()?.as_object().cloned()))
            .maybe_annotations(meta.and_then(|m| m.annotations.as_ref()?.as_object().cloned()))
            .maybe_executor(meta.and_then(|m| m.executor).map(executor_str))
            .maybe_mcp_server(meta.and_then(|m| m.mcp_server.clone()))
            .maybe_identifier(meta.and_then(|m| m.identifier.clone()))
            .extensions(extensions.clone())
            .build(),
    )
}

pub(crate) fn project_content_block(
    block: &ContentBlock,
    offload: bool,
    media_blobs: &mut BTreeMap<String, OffloadedBlob>,
) -> Option<ContentPart> {
    match block {
        ContentBlock::Text { text, .. } | ContentBlock::Refusal { text, .. } => {
            (!text.is_empty()).then(|| ContentPart::text(text.clone()))
        }
        ContentBlock::Reasoning {
            text,
            summary,
            seal,
            redacted,
            ..
        } => {
            let signature = seal.as_deref().map(seal_signature);
            let (body, summarized) = if !text.is_empty() {
                (Some(text.clone()), None)
            } else if !summary.is_empty() {
                (Some(summary.join("\n")), Some(true))
            } else if *redacted || signature.is_some() {
                (None, None)
            } else {
                return None;
            };
            Some(ContentPart::reasoning(
                ReasoningContent::builder()
                    .maybe_text(body)
                    .maybe_summarized(summarized)
                    .maybe_signature(signature)
                    .build(),
            ))
        }
        ContentBlock::Json { value, .. } => match value {
            Value::Object(map) => Some(ContentPart::data(map.clone())),
            other => Some(ContentPart::text(other.to_string())),
        },
        ContentBlock::Image { source, .. }
        | ContentBlock::Audio { source, .. }
        | ContentBlock::File { source, .. } => {
            project_media_source(source, offload, media_blobs).map(ContentPart::media)
        }
        ContentBlock::Native { json, .. } if block.native_compaction().is_none() => {
            Some(ContentPart::text(json.to_string()))
        }
        _ => None,
    }
}

pub(crate) fn project_output_block(
    block: &ContentBlock,
    offload: bool,
    media_blobs: &mut BTreeMap<String, OffloadedBlob>,
) -> Option<OutputContentPart> {
    let cp = project_content_block(block, offload, media_blobs)?;
    Some(OutputContentPart {
        part_type: cp.part_type,
        text: cp.text,
        reasoning: cp.reasoning,
        data: cp.data,
        source: cp.source,
        truncated_fields: cp.truncated_fields,
        extensions: cp.extensions,
    })
}

fn project_media_source(
    source: &ProtoMediaSource,
    offload: bool,
    media_blobs: &mut BTreeMap<String, OffloadedBlob>,
) -> Option<MediaSource> {
    let blob = match source {
        ProtoMediaSource::Blob(blob) => (**blob).clone(),
        ProtoMediaSource::Url { url, media_type } => BlobReference::builder()
            .uri(url.clone())
            .media_type(
                media_type
                    .clone()
                    .or_else(|| source.effective_media_type())
                    .unwrap_or_else(|| "application/octet-stream".to_owned()),
            )
            .build(),
        ProtoMediaSource::Base64 { media_type, data } => {
            let trimmed = data.trim();
            if trimmed.is_empty() {
                return None;
            }
            if offload && let Some(decoded) = decode_base64_lenient(trimmed) {
                offload_bytes(&decoded, media_type, media_blobs)
            } else {
                let uri = format!("data:{media_type};base64,{trimmed}");
                BlobReference::builder()
                    .uri(uri)
                    .media_type(media_type.clone())
                    .build()
            }
        }
        ProtoMediaSource::File {
            file_id,
            media_type,
            ..
        } => BlobReference::builder()
            .uri(file_id.clone())
            .media_type(
                media_type
                    .clone()
                    .unwrap_or_else(|| "application/octet-stream".to_owned()),
            )
            .build(),
        _ => return None,
    };
    Some(MediaSource::builder().blob(blob).build())
}

fn decode_base64_lenient(data: &str) -> Option<Vec<u8>> {
    let engine = match (
        data.bytes().any(|b| matches!(b, b'-' | b'_')),
        data.ends_with('='),
    ) {
        (false, true) => general_purpose::STANDARD,
        (false, false) => general_purpose::STANDARD_NO_PAD,
        (true, true) => general_purpose::URL_SAFE,
        (true, false) => general_purpose::URL_SAFE_NO_PAD,
    };
    engine.decode(data).ok()
}

fn seal_signature(seal: &ReasoningSeal) -> String {
    seal.value.clone()
}

fn extract_compaction_summary(
    call: Option<mpx_graph::ThreadCall<'_>>,
    summary: &Locator,
) -> Option<String> {
    let &Locator::Input {
        message,
        block: Some(block),
        ..
    } = summary
    else {
        return None;
    };
    let node = call?.submitted(message).ok()?.into_iter().next()?;
    match node.message.content.get(block)? {
        ContentBlock::Text { text, .. } if !text.is_empty() => Some(text.clone()),
        block => block.native_compaction()?.summary.map(str::to_owned),
    }
}

fn resolve_delegation_anchor(
    parent: &mut ProjectedThread,
    launches: &[Locator],
    child_trajectory_id: &str,
) -> Option<(usize, Option<String>)> {
    for locator in launches {
        let launch_call_id = locator.call_id();
        for (step_idx, step) in parent.tws.steps.iter_mut().enumerate() {
            let step_call_id = parent
                .step_call_ids
                .get(step_idx)
                .and_then(Option::as_deref);
            if step_call_id != Some(launch_call_id) {
                continue;
            }
            let step_id = step.step_id?;
            if let Locator::Reply {
                block: Some(block_idx),
                ..
            } = locator
            {
                let blocks = parent.action_call_blocks.get(step_idx);
                for (act_idx, action) in step.actions.iter_mut().enumerate() {
                    let loc_block = blocks.and_then(|b| b.get(act_idx)).copied().flatten();
                    if loc_block == Some(*block_idx) {
                        attach_subagent_canonical(action, child_trajectory_id);
                        return Some((step_id, Some(action.action_id.clone())));
                    }
                }
            }
            return Some((step_id, None));
        }
    }
    None
}

fn attach_subagent_canonical(action: &mut Action, child_trajectory_id: &str) {
    let new_sub = CanonicalSubagent::builder()
        .trajectory_id(child_trajectory_id.to_owned())
        .build();
    match action.canonical.as_mut() {
        None => {
            action.canonical = Some(
                CanonicalAction::builder()
                    .action_type("subagent")
                    .subagent(new_sub)
                    .build(),
            );
        }
        Some(existing) if existing.subagent.is_some() => {
            let prev = existing.subagent.take().expect("checked");
            let first = CanonicalAction::builder()
                .action_type("subagent")
                .subagent(prev)
                .build();
            let second = CanonicalAction::builder()
                .action_type("subagent")
                .subagent(new_sub)
                .build();
            existing.action_type = Some("multi".to_owned());
            existing.multi = Some(
                CanonicalMultiAction::builder()
                    .actions(vec![first, second])
                    .build(),
            );
        }
        Some(existing) if existing.multi.is_some() => {
            if let Some(multi) = existing.multi.as_mut() {
                multi.actions.push(
                    CanonicalAction::builder()
                        .action_type("subagent")
                        .subagent(new_sub)
                        .build(),
                );
            }
        }
        Some(existing) => {
            existing.action_type = Some("subagent".to_owned());
            existing.subagent = Some(new_sub);
        }
    }
}

// Sibling retries can submit the same output from different request records.
fn shared_action_fields(ext: &Extensions) -> impl Iterator<Item = (&str, &str, &Value)> {
    ext.iter().flat_map(|(namespace, fields)| {
        fields.iter().filter_map(move |(key, value)| {
            if namespace == MPX_EVIDENCE_NAMESPACE && key == "result_locator" {
                return None;
            }
            Some((namespace, key.as_str(), value))
        })
    })
}

// Compare by reference: tool arguments and outputs can be large.
fn same_action(a: &Action, b: &Action) -> bool {
    a.action_id == b.action_id
        && a.event_ids == b.event_ids
        && a.action_type == b.action_type
        && a.parent_action_id == b.parent_action_id
        && a.executor == b.executor
        && a.environment_name == b.environment_name
        && a.task_id == b.task_id
        && a.task_detached == b.task_detached
        && a.errored == b.errored
        && a.error == b.error
        && a.name == b.name
        && a.uri == b.uri
        && a.arguments == b.arguments
        && a.approval == b.approval
        && a.output == b.output
        && a.canonical == b.canonical
        && a.model == b.model
        && a.metrics == b.metrics
        && a.start_time == b.start_time
        && a.end_time == b.end_time
        && a.truncated_fields == b.truncated_fields
        && shared_action_fields(&a.extensions).eq(shared_action_fields(&b.extensions))
}

fn common_step_prefix(parent: &ProjectedThread, child: &ProjectedThread) -> usize {
    parent
        .tws
        .steps
        .iter()
        .zip(&child.tws.steps)
        .zip(parent.step_call_ids.iter().zip(&child.step_call_ids))
        .take_while(|((a, b), (a_call, b_call))| {
            a_call == b_call
                && a.source == b.source
                && a.content == b.content
                && a.compaction == b.compaction
                && a.actions.len() == b.actions.len()
                && a.actions
                    .iter()
                    .zip(&b.actions)
                    .all(|(x, y)| same_action(x, y))
        })
        .count()
}

fn delegation_depth(mut thread: Thread<'_>) -> usize {
    let mut depth = 0;
    while let Some(delegation) = thread.delegation() {
        depth += 1;
        thread = delegation.parent;
        if depth > 64 {
            break;
        }
    }
    depth
}

fn collect_ancestors(
    mut thread: Thread<'_>,
    trunk_id_by_thread: &HashMap<String, String>,
) -> Vec<String> {
    let mut ancestors = Vec::new();
    let mut guard = 0;
    while let Some(delegation) = thread.delegation() {
        if guard > 64 {
            break;
        }
        guard += 1;
        let p = delegation.parent;
        let key = p.id().map_or_else(|| p.root().id.to_owned(), str::to_owned);
        let id = trunk_id_by_thread
            .get(&key)
            .cloned()
            .unwrap_or_else(|| p.id().unwrap_or_else(|| p.tip()).to_owned());
        ancestors.push(id);
        thread = p;
    }
    ancestors.reverse();
    ancestors
}

fn allocate_unique_id(preferred: &str, used: &mut HashSet<String>) -> String {
    let mut id = preferred.to_owned();
    if id.is_empty() {
        "traj-1".clone_into(&mut id);
    }
    if used.insert(id.clone()) {
        return id;
    }
    let mut n = 2_usize;
    loop {
        let candidate = format!("{id}-{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

pub(crate) fn parse_user_agent(user_agent: &str) -> Option<(&str, &str)> {
    let (name, version) = user_agent
        .split_ascii_whitespace()
        .next()?
        .split_once('/')?;
    (!name.is_empty() && !version.is_empty()).then_some((name, version))
}

pub(crate) const fn executor_str(executor: ToolExecutor) -> &'static str {
    match executor {
        ToolExecutor::Environment => "environment",
        ToolExecutor::Provider => "provider",
        ToolExecutor::External => "external",
        ToolExecutor::Client | _ => "client",
    }
}

pub(crate) fn map_stop_reason(token: &EnumToken<StopReason>) -> String {
    match token.value() {
        Some(StopReason::EndTurn | StopReason::StopSequence) => "completed".to_owned(),
        Some(StopReason::ToolUse) => "tools".to_owned(),
        Some(StopReason::MaxTokens) => "max_tokens".to_owned(),
        Some(StopReason::Incomplete) => "cancelled".to_owned(),
        Some(StopReason::Refusal(_)) => "refused".to_owned(),
        _ => token.text().to_owned(),
    }
}

fn project_approval(value: &mpx_graph::ApprovalInfo) -> Result<super::ApprovalInfo> {
    use mpx_graph::{ApprovalAuthority, ApprovalDecision};
    let decision = match value.decision {
        ApprovalDecision::Approved => "approved",
        ApprovalDecision::Rejected => "rejected",
        ApprovalDecision::Timeout => "timeout",
        _ => return Err(crate::Error::Invalid("unknown approval decision".into())),
    };
    let authority = match value.authority {
        ApprovalAuthority::User => "user",
        ApprovalAuthority::Agent => "agent",
        ApprovalAuthority::Policy => "policy",
        _ => return Err(crate::Error::Invalid("unknown approval authority".into())),
    };
    Ok(super::ApprovalInfo::builder()
        .decision(decision)
        .authority(authority)
        .maybe_reason(value.reason.clone())
        .maybe_reviewer(value.reviewer.clone())
        .maybe_decision_time(
            value
                .decision_time_ns
                .filter(|&ns| ns != 0)
                .map(format_timestamp_ns)
                .transpose()?,
        )
        .extensions(value.extensions.clone())
        .build())
}

const fn action_is_llm_call(action: &Action, m: &StepMetrics) -> bool {
    action.model.is_some()
        || m.input_tokens.is_some()
        || m.output_tokens.is_some()
        || m.cache_read_tokens.is_some()
        || m.cache_write_tokens.is_some()
        || m.reasoning_tokens.is_some()
        || m.cost_usd.is_some()
        || m.response_id.is_some()
}

fn prune_turn_directory(tws: &mut TrajectoryWithSteps) {
    let remaining: HashSet<String> = tws
        .steps
        .iter()
        .filter_map(|step| {
            step.extensions
                .namespace(MPX_TURN_NAMESPACE)
                .and_then(|m| m.get("id"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .collect();
    let Some(mut turn_ns) = tws
        .trajectory
        .extensions
        .namespace(MPX_TURN_NAMESPACE)
        .cloned()
    else {
        return;
    };
    if let Some(Value::Object(turns)) = turn_ns.get_mut("turns") {
        turns.retain(|id, _| remaining.contains(id));
        if turns.is_empty() {
            tws.trajectory
                .extensions
                .remove_namespace(MPX_TURN_NAMESPACE);
        } else {
            tws.trajectory
                .extensions
                .insert_namespace(MPX_TURN_NAMESPACE, turn_ns);
        }
    }
}

fn action_metrics(action: &mpx_graph::Action) -> Option<StepMetrics> {
    let start = action.start_time_ns.filter(|&ns| ns != 0)?;
    let end = action.end_time_ns.filter(|&ns| ns != 0)?;
    let ns = end.checked_sub(start)?;
    #[allow(clippy::cast_precision_loss)]
    let ms = ns as f64 / 1e6;
    Some(StepMetrics::builder().duration_ms(ms).build())
}
