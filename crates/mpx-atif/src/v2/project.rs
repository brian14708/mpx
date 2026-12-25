//! Deterministic projection from [`mpx_graph::MessageGraph`] (and optional store enrichment)
//! into an ATIF v2.0 `trajectories` document (`AtifTrajectoriesDocument`).

use std::collections::{BTreeMap, HashMap, HashSet};

use base64::{Engine as _, engine::general_purpose};
use bon::Builder;
use mpx_graph::{CallMetrics, Locator, MessageGraph, StepPart, StepSource, Thread};
use mpx_model::{
    BlobReference, Block, EnumToken, Extensions, MediaSource as ProtoMediaSource, ReasoningSeal,
    StopReason, Tool, ToolExecutor, ToolOutput, Usage,
};
use serde_json::{Map, Value};

use crate::{Result, events};

use super::{
    io::{format_timestamp_ns, parse_timestamp_ns},
    truncate::{OffloadedBlob, TruncationConfig, offload_bytes, truncate_with_blobs},
    wire::{
        Action, AgentMetadata, AtifTrajectoriesDocument, CanonicalAction, CanonicalMultiAction,
        CanonicalSubagent, CompactionInfo, ContentPart, DocumentManifest, DocumentMeta,
        DocumentType, ErrorInfo, ExtensionRecord, FinalMetrics, GranularTokenUsage, MediaSource,
        ModelMetadata, OutputContentPart, ReasoningContent, SCHEMA_VERSION, Session, SessionRecord,
        Step, StepMetrics, ToolDefinition, Trajectory, TrajectoryRecord, TrajectoryWithSteps,
    },
};

/// Reverse-DNS namespace used to link ATIF v2.0 records back to MPX boundary evidence.
pub const MPX_EVIDENCE_NAMESPACE: &str = "mpx.evidence";
/// Reverse-DNS namespace for native turn identifiers and turn timing directory.
pub const MPX_TURN_NAMESPACE: &str = "mpx.turn";
const MPX_CONTEXT_NAMESPACE: &str = "mpx.context";
const REPLAYED_STEP_IDS: &str = "replayed_step_ids";

impl From<&mpx_model::ApiError> for ErrorInfo {
    fn from(error: &mpx_model::ApiError) -> Self {
        Self::builder()
            .maybe_code(error.code.clone())
            .message(error.message.clone())
            .build()
    }
}

impl CompactionInfo {
    fn project(compaction: &mpx_graph::StepCompaction, start: usize, marker: usize) -> Self {
        let end = (start < marker).then_some(marker - 1);
        let mut extensions = Extensions::new();
        if !compaction.replayed_step_ids.is_empty() {
            extensions.insert_namespace(
                MPX_CONTEXT_NAMESPACE,
                Map::from_iter([(
                    REPLAYED_STEP_IDS.into(),
                    compaction.replayed_step_ids.clone().into(),
                )]),
            );
        }
        Self::builder()
            .boundary("replace")
            .maybe_step_id_start(end.map(|_| start))
            .maybe_step_id_end(end)
            .maybe_summary(compaction.summary.clone())
            .extensions(extensions)
            .build()
    }

    /// Original step IDs of prompts carried forward by MPX, in replacement input order.
    pub fn replayed_step_ids(&self) -> impl Iterator<Item = usize> {
        self.extensions
            .namespace(MPX_CONTEXT_NAMESPACE)
            .and_then(|context| context.get(REPLAYED_STEP_IDS))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|id| usize::try_from(id.as_u64()?).ok())
    }
}

/// Configuration for projecting MPX graphs into ATIF v2.0.
#[derive(Debug, Clone, PartialEq, Eq, Builder)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent export controls are explicit public options"
)]
pub struct ProjectOptions {
    /// Include terminal interruptions by default, preserving partial replies.
    #[builder(default = mpx_graph::TipPolicy::IncludeInterrupted)]
    pub tip_policy: mpx_graph::TipPolicy,
    /// Keep the newest usable conversation as the trunk while retaining
    /// interrupted attempts as off-trunk branches. This lets a viewer inspect
    /// a meaningful interruption without replacing the main history.
    #[builder(default = false)]
    pub include_interrupted_branches: bool,
    /// Emit in-file rewind/retry/interrupted branches in Delta Mode (`parent_steps_excluded: true`).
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

    /// Out-of-band records to emit at EOF. Trajectory targets use IDs from
    /// this session's standalone projection. Combining sessions remaps these
    /// targets along with the trajectories, leaving payloads unchanged.
    pub extensions: &'a [ExtensionRecord],
}

/// Projects one or more MPX sessions into a single ATIF v2.0 `trajectories` document.
///
/// Session exports include terminal interruptions by default. Set
/// [`ProjectOptions::tip_policy`] to [`mpx_graph::TipPolicy::Conversation`]
/// to use the graph's usual navigation tips. Offloading returns payloads
/// extracted from inline content. Existing digest references are retained.
/// To package those bytes use [`super::write_archive_tar_zst_with_resolver`].
///
/// # Errors
/// Returns an error for conflicting trajectory ownership, or if graph
/// inspection or timestamp formatting fails.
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
        let mut ids = SessionIds::new(&mut used_ids, input.extensions);
        let projected = project_single_session(input, options, &mut media_blobs, &mut ids)?;
        if let Some(session_rec) = projected.session {
            sessions.push(session_rec);
        }
        trajectories.extend(projected.trajectories);
        for mut row in input.extensions.iter().cloned() {
            if let Some(target) = &mut row.trajectory_id
                && let Some(id) = ids.remapped.get(target)
            {
                target.clone_from(id);
            }
            extensions.push(row);
        }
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

    doc.validate_extension_targets()?;
    let offloaded = truncate_with_blobs(&mut doc, &options.truncation, media_blobs);

    if options.include_manifest {
        doc.meta.manifest = Some(build_manifest(&doc.sessions, &doc.trajectories));
    }

    Ok((doc, offloaded))
}

struct ProjectedSession {
    session: Option<SessionRecord>,
    trajectories: Vec<TrajectoryWithSteps>,
}

struct ProjectedThread<'a> {
    source: Thread<'a>,
    tws: TrajectoryWithSteps,
    /// Per-step originating `call_id` (aligned with `tws.steps`).
    step_call_ids: Vec<Option<String>>,
    /// Invocation locations, including launches first seen in submitted history.
    action_locations: Vec<Vec<Option<Locator>>>,
}

impl ProjectedThread<'_> {
    fn attach_branch(&mut self, branch: &mut Self, shared: usize, reason: &str) {
        attach_child(
            &mut self.tws,
            &mut branch.tws,
            reason,
            (shared > 0).then_some(shared),
            None,
        );
        // Only native steps can own launches. Defer copying the prefix
        // until all workers have been attached to their launch actions.
        branch.tws.steps.drain(..shared);
        branch.step_call_ids.drain(..shared);
        branch.action_locations.drain(..shared);
    }

    fn finish_group(group: &mut [Self], delta: bool) -> Result<()> {
        let Some((trunk, branches)) = group.split_first_mut() else {
            return Ok(());
        };
        trunk.finish()?;
        for branch in branches {
            if let Some(shared) = branch.tws.trajectory.parent_step_id {
                if delta {
                    branch.tws.trajectory.parent_steps_excluded = Some(true);
                } else {
                    branch.tws.trajectory.parent_steps_excluded = Some(false);
                    let reason = &branch.tws.trajectory.parent_reason;
                    let prefix = trunk.tws.steps[..shared].iter().cloned().map(|mut step| {
                        step.original_trajectory_id = Some(trunk.tws.trajectory_id.clone());
                        step.original_trajectory_reason.clone_from(reason);
                        step
                    });
                    branch.tws.steps.splice(..0, prefix);
                    branch
                        .step_call_ids
                        .splice(..0, trunk.step_call_ids[..shared].iter().cloned());
                }
            }
            branch.finish()?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        let mut directory = Map::new();
        for step in &self.tws.steps {
            if let Some(id) = step
                .extensions
                .namespace(MPX_TURN_NAMESPACE)
                .and_then(|m| m.get("id"))
                .and_then(Value::as_str)
                && !directory.contains_key(id)
            {
                let timing = self.source.turn_timing(id).unwrap_or_default();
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
            self.tws.trajectory.extensions.insert_namespace(
                MPX_TURN_NAMESPACE,
                Map::from_iter([("turns".into(), Value::Object(directory))]),
            );
        }
        finalize_trajectory_rollups(&mut self.tws);
        Ok(())
    }
}

fn ordered_group_heads(graph: &MessageGraph, policy: mpx_graph::TipPolicy) -> Vec<Thread<'_>> {
    // Use the graph's own tip groups so unrelated anonymous roots and
    // identified threads cannot collide even if their IDs are identical.
    let mut groups: Vec<_> = graph
        .tips_with_policy(policy)
        .filter(|tip| {
            tip.tips_with_policy(policy)
                .next()
                .is_some_and(|head| head.tip_id() == tip.tip_id())
        })
        .collect();
    // A worker can be launched on any parent branch. Project all parent
    // histories before choosing the worker's actual launch trajectory.
    groups.sort_by_cached_key(|head| (delegation_depth(*head), !head.is_main()));
    groups
}

#[expect(
    clippy::too_many_lines,
    reason = "session projection keeps group and branch ordering adjacent"
)]
fn project_single_session(
    input: &SessionInput<'_>,
    options: &ProjectOptions,
    media_blobs: &mut BTreeMap<String, OffloadedBlob>,
    ids: &mut SessionIds<'_>,
) -> Result<ProjectedSession> {
    let session_id_str = input.graph.session();
    let session_id = (!session_id_str.is_empty()).then(|| session_id_str.to_owned());
    let groups = ordered_group_heads(input.graph, options.tip_policy);
    if groups.is_empty() {
        return Ok(ProjectedSession {
            session: None,
            trajectories: Vec::new(),
        });
    }

    let trunk_ids: Vec<_> = groups
        .iter()
        .map(|head| ids.allocate(head.id().unwrap_or_else(|| head.tip_id()), None))
        .collect();
    let mut ranges = HashMap::<&str, std::ops::Range<usize>>::new();
    let mut projected = Vec::<ProjectedThread<'_>>::new();
    for (head, (trunk_id, local_id)) in groups.into_iter().zip(trunk_ids) {
        let start = projected.len();
        let head_steps = head.steps();
        let mut trunk = project_thread_to_v2(
            head,
            &head_steps,
            &trunk_id,
            session_id.as_deref(),
            input.graph,
            options,
            media_blobs,
        )?;
        if let Some(delegation) = head.delegation()
            && let Some(parent) = delegation
                .parent
                .tips_with_policy(options.tip_policy)
                .next()
            && let Some(range) = ranges.get(parent.tip_id())
        {
            let parents = &mut projected[range.clone()];
            let (idx, step, action) =
                resolve_delegation_anchor(parents, delegation.launches, &trunk_id, input.graph);
            attach_child(
                &mut parents[idx].tws,
                &mut trunk.tws,
                "subagent",
                step,
                action,
            );
        }
        projected.push(trunk);

        // The first tip in a group is the newest. Compare every alternate
        // against that same full history, even for Delta Mode exports.
        // Conversation navigation normally omits interrupted attempts. A
        // viewer can retain them as branches without letting a newer
        // interrupted attempt replace the usable conversation head.
        let branch_policy = if options.include_interrupted_branches
            && options.tip_policy == mpx_graph::TipPolicy::Conversation
        {
            mpx_graph::TipPolicy::IncludeInterrupted
        } else {
            options.tip_policy
        };
        let mut counters = HashMap::new();
        for tip in head
            .tips_with_policy(branch_policy)
            .filter(|tip| tip.tip_id() != head.tip_id())
        {
            let branch_steps = tip.steps();
            let same_origin = head.external_parent() == tip.external_parent();
            let shared = if same_origin {
                common_step_prefix(&head_steps, &branch_steps)
            } else {
                0
            };
            let mut branch = project_thread_to_v2(
                tip,
                &branch_steps,
                "",
                session_id.as_deref(),
                input.graph,
                options,
                media_blobs,
            )?;
            let trunk = &mut projected[start];
            let reason = if same_origin && is_retry(trunk, &branch, shared, input.graph) {
                "retry"
            } else if same_origin && is_interrupted_attempt(&branch, shared) {
                "interrupted"
            } else {
                "rewind"
            };
            let counter = counters.entry(reason).or_insert(0_usize);
            *counter += 1;
            branch.tws.trajectory_id = ids.branch(
                &trunk_id,
                local_id.as_deref(),
                &format!("#{reason}-{counter}"),
            );
            trunk.attach_branch(&mut branch, shared, reason);
            projected.push(branch);
        }
        ranges.insert(head.tip_id(), start..projected.len());
    }

    for range in ranges.into_values() {
        ProjectedThread::finish_group(&mut projected[range], options.delta_mode)?;
    }
    let session_record = session_id.map(|sid| {
        build_session_record(
            &sid,
            projected
                .iter()
                .map(|p| (&p.tws, p.step_call_ids.as_slice())),
        )
    });
    Ok(ProjectedSession {
        session: session_record,
        trajectories: projected.into_iter().map(|p| p.tws).collect(),
    })
}

// A standalone record can be auxiliary or interrupted. Select it directly
// instead of filtering it through the session's visible tips.
pub(super) fn project_call(
    session_id: Option<&str>,
    trajectory_id: &str,
    record: &mpx_graph::CallRecord,
    enrichment: Option<&CallMetrics>,
    options: &ProjectOptions,
) -> Result<TrajectoryWithSteps> {
    let mut graph = MessageGraph::from_calls(session_id.unwrap_or_default(), [record.clone()])?;
    if let Some(metrics) = enrichment {
        graph = graph.with_call_metrics(BTreeMap::from([(record.id.clone(), metrics.clone())]));
    }
    let thread = graph.thread(&record.id).expect("inserted call");
    let mut projected = project_thread_to_v2(
        thread,
        &thread.steps(),
        trajectory_id,
        session_id,
        &graph,
        options,
        &mut BTreeMap::new(),
    )?;
    projected.finish()?;
    Ok(projected.tws)
}

#[expect(
    clippy::too_many_lines,
    reason = "thread projection keeps step, action, and metric conversion rules together"
)]
fn project_thread_to_v2<'a>(
    thread: Thread<'a>,
    ir_steps: &[mpx_graph::Step],
    trajectory_id: &str,
    session_id: Option<&str>,
    graph: &MessageGraph,
    options: &ProjectOptions,
    media_blobs: &mut BTreeMap<String, OffloadedBlob>,
) -> Result<ProjectedThread<'a>> {
    let enrichment = graph.call_metrics();

    // Collect harness/agent metadata and MCP-aligned tool definitions across the thread.
    let mut agent_name: Option<String> = None;
    let mut agent_version: Option<String> = None;
    let mut default_model_name: Option<String> = None;
    let mut default_provider: Option<String> = None;
    let mut tools_by_name: BTreeMap<String, ToolDefinition> = BTreeMap::new();
    let mut last_tools = None;

    for call in thread.calls() {
        let record = call.envelope();
        if let Some(ua) = record.user_agent.as_deref()
            && let Some((name, version)) = crate::agent_from_user_agent(ua)
        {
            agent_name = Some(name.to_owned());
            agent_version = Some(version.to_owned());
        }
        if default_provider.is_none()
            && let Some(enrich) = enrichment.get(call.id())
        {
            default_provider.clone_from(&enrich.provider);
        }
        // Repeated declarations share the same catalog in stored conversations.
        // Revisit a catalog after a change so the last definition still wins.
        let tools = &record.request.tools;
        if last_tools == Some(tools) {
            continue;
        }
        last_tools = Some(tools);
        for tool in tools {
            if let Some(def) = project_tool_definition(tool) {
                tools_by_name.insert(def.name.clone(), def);
            }
        }
    }

    let mut steps = Vec::with_capacity(ir_steps.len());
    let mut step_call_ids = Vec::with_capacity(ir_steps.len());
    let mut action_locations = Vec::with_capacity(ir_steps.len());
    let mut context_start = 1;

    for ir_step in ir_steps {
        let call = ir_step
            .call_id
            .as_deref()
            .and_then(|id| graph.call_path(id))
            .map(|path| &path.envelope);
        let enrich = ir_step.call_id.as_deref().and_then(|id| enrichment.get(id));

        if default_model_name.is_none() && ir_step.model.is_some() {
            default_model_name.clone_from(&ir_step.model);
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
        for ir_act in &ir_step.actions {
            let args = project_arguments(&ir_act.arguments);
            let output = project_results(
                &ir_act.results,
                &mut tools_by_name,
                options.truncation.offload_blobs,
                media_blobs,
            )?;

            let mut act_ext = ir_act.extensions.clone();
            if let Some(Locator::Reply {
                call,
                block: Some(block),
            }) = &ir_act.call_locator
                && let Some(data) = events::payload(graph.events_for_reply_block(call, *block))
            {
                events::insert(&mut act_ext, data);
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
                    .maybe_errored(ir_act.errored)
                    .name(tool_name(
                        ir_act.name.namespace.as_deref(),
                        &ir_act.name.local,
                    ))
                    .maybe_arguments(args)
                    .output(output)
                    .extensions(act_ext)
                    .build(),
            );
        }

        let citations = ir_step.citations.clone();

        let compaction = ir_step.compaction.as_deref().map(|compaction| {
            let info = CompactionInfo::project(compaction, context_start, ir_step.step_id);
            context_start = ir_step.step_id + 1;
            info
        });

        let response = call.and_then(|c| c.outcome.observed_response());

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
            events::insert(&mut step_ext, data);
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

        let stop_reason = if ir_step.error.is_some() && ir_step.stop_reason.is_none() {
            Some("errored".to_owned())
        } else {
            ir_step
                .stop_reason
                .as_ref()
                .map(map_stop_reason)
                .or_else(|| {
                    (ir_step.source == StepSource::Agent && !actions.is_empty())
                        .then(|| "tools".to_owned())
                })
        };

        step_call_ids.push(ir_step.call_id.clone());
        action_locations.push(
            ir_step
                .actions
                .iter()
                .map(|a| a.call_locator.clone())
                .collect(),
        );
        steps.push(
            Step::builder()
                .step_id(ir_step.step_id)
                .source(match ir_step.source {
                    StepSource::User => "user",
                    StepSource::Agent => "agent",
                    _ => "system",
                })
                .maybe_start_time(start_time)
                .maybe_end_time(end_time)
                .maybe_model(model_override)
                .maybe_compaction(compaction)
                .content(content)
                .actions(actions)
                .citations(citations)
                .maybe_error(ir_step.error.as_deref().map(ErrorInfo::from))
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
    if options.include_evidence_extensions {
        let mut ev = Map::new();
        ev.insert(
            "tip_call_id".to_owned(),
            Value::String(thread.tip_id().to_owned()),
        );
        if let Some(tid) = thread.id() {
            ev.insert("thread_id".to_owned(), Value::String(tid.to_owned()));
        }
        traj_ext.insert_namespace(MPX_EVIDENCE_NAMESPACE, ev);
    }

    let trajectory = Trajectory::builder()
        .ancestor_trajectory_ids(Vec::new())
        .trajectory_depth(0)
        .maybe_title(thread.label())
        .status(status)
        .maybe_error(steps.last().and_then(|step| step.error.clone()))
        .agent(agent)
        .extensions(traj_ext)
        .build();

    let tws = TrajectoryWithSteps::builder()
        .maybe_session_id(session_id.map(str::to_owned))
        .trajectory_id(trajectory_id.to_owned())
        .trajectory(trajectory)
        .steps(steps)
        .build();

    Ok(ProjectedThread {
        source: thread,
        tws,
        step_call_ids,
        action_locations,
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
    let mut metrics = MetricsRollup::default();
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
            metrics.add_step(step, count_call);
        }
    }

    let start_time = earliest.map(|(_, s)| s);
    let end_time = latest.map(|(_, s)| s);
    let final_metrics = metrics.finish(start_time.as_deref(), end_time.as_deref());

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

/// Computes `FinalMetrics` over `steps` using ATIF v2.0's inclusive token, `total_llm_calls`,
/// all-or-nothing `total_cost_usd`, and uniform `cost_source` rollup rules.
#[must_use]
pub(crate) fn compute_final_metrics(
    steps: &[Step],
    start_time: Option<&str>,
    end_time: Option<&str>,
) -> FinalMetrics {
    let mut metrics = MetricsRollup::default();
    for step in steps {
        metrics.add_step(step, true);
    }
    metrics.finish(start_time, end_time)
}

#[derive(Default)]
struct MetricsRollup {
    totals: FinalMetrics,
    granular: BTreeMap<(Option<String>, Option<String>), GranularTokenUsage>,
    steps: u64,
    calls: u64,
    missing_cost: bool,
    cost_source: UniformCostSource,
}

impl MetricsRollup {
    fn add_step(&mut self, step: &Step, count_call: bool) {
        self.steps = self.steps.saturating_add(1);
        if count_call {
            let calls = count_step_llm_calls(step);
            self.calls = self.calls.saturating_add(calls);
            if let Some(metrics) = &step.metrics {
                self.add_metrics(metrics);
            } else if calls > 0 {
                self.missing_cost = true;
            }
        }
        for action in &step.actions {
            if let Some(metrics) = &action.metrics {
                self.calls = self.calls.saturating_add(1);
                self.add_metrics(metrics);
            }
        }
    }

    fn add_metrics(&mut self, metrics: &StepMetrics) {
        fn add(total: &mut Option<u64>, value: Option<u64>) {
            if let Some(value) = value {
                *total = Some(total.unwrap_or_default().saturating_add(value));
            }
        }

        for slice in &metrics.granular {
            let key = (slice.model_name.clone(), slice.modality.clone());
            let total = self
                .granular
                .entry(key)
                .or_insert_with(|| GranularTokenUsage {
                    model_name: slice.model_name.clone(),
                    modality: slice.modality.clone(),
                    ..Default::default()
                });
            add(&mut total.input_tokens, slice.input_tokens);
            add(&mut total.output_tokens, slice.output_tokens);
            add(&mut total.cache_read_tokens, slice.cache_read_tokens);
            add(&mut total.cache_write_tokens, slice.cache_write_tokens);
            add(&mut total.reasoning_tokens, slice.reasoning_tokens);
            if let Some(cost) = slice.cost_usd {
                *total.cost_usd.get_or_insert(0.0) += cost;
            }
        }

        let totals = &mut self.totals;
        add(&mut totals.total_input_tokens, metrics.input_tokens);
        add(&mut totals.total_output_tokens, metrics.output_tokens);
        add(
            &mut totals.total_cache_read_tokens,
            metrics.cache_read_tokens,
        );
        add(
            &mut totals.total_cache_write_tokens,
            metrics.cache_write_tokens,
        );
        add(&mut totals.total_reasoning_tokens, metrics.reasoning_tokens);

        if let Some(cost) = metrics.cost_usd.filter(|c| c.is_finite()) {
            *totals.total_cost_usd.get_or_insert(0.0) += cost;
            if let Some(source) = &metrics.cost_source {
                self.cost_source.observe(source);
            }
        } else {
            self.missing_cost = true;
        }
    }

    fn finish(self, start_time: Option<&str>, end_time: Option<&str>) -> FinalMetrics {
        let mut totals = self.totals;
        totals.granular = self.granular.into_values().collect();
        totals.total_steps = Some(self.steps);
        totals.total_llm_calls = Some(self.calls);

        // ATIF v2.0 requires an inclusive total alongside a token subset.
        if totals.total_input_tokens.is_none() {
            totals.total_cache_read_tokens = None;
            totals.total_cache_write_tokens = None;
        }
        if totals.total_output_tokens.is_none() {
            totals.total_reasoning_tokens = None;
        }
        if self.missing_cost {
            totals.total_cost_usd = None;
        } else {
            totals.cost_source = self.cost_source.into_option();
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "duration rollups are intentionally represented as floating-point milliseconds"
        )]
        if let Some(start) = start_time.and_then(parse_timestamp_ns)
            && let Some(end) = end_time.and_then(parse_timestamp_ns)
            && end >= start
        {
            totals.total_duration_ms = Some((end - start) as f64 / 1_000_000.0);
        }
        totals
    }
}

#[derive(Default)]
enum UniformCostSource {
    #[default]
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

/// Derives `Trajectory.status` from the last step's `stop_reason` during consolidation.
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

/// Builds lightweight ATIF v2.0 `meta.manifest` previews.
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
    response: Option<&mpx_model::ModelResponse>,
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
        m.response_id = Some(resp.id.as_str().to_owned());
    }
    if let Some(e) = enrich {
        m.cost_usd = e.cost_usd.filter(|c| c.is_finite());
        if m.cost_usd.is_some() {
            m.cost_source.clone_from(&e.cost_source);
        }
        m.retry_count = e.retry_count.filter(|&r| r > 0);
        #[expect(
            clippy::cast_precision_loss,
            reason = "duration rollups are intentionally represented as floating-point milliseconds"
        )]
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
    call: Option<&mpx_graph::CallRecord>,
    enrich: Option<&CallMetrics>,
) -> Option<ModelMetadata> {
    let different_model = step_model.filter(|m| Some(*m) != default_model);
    let effort = call.and_then(|c| c.request.reasoning_effort_label());

    if different_model.is_none() && effort.is_none() {
        return None;
    }
    Some(
        ModelMetadata::builder()
            .maybe_name(different_model.map(str::to_owned))
            .maybe_provider(enrich.and_then(|e| e.provider.clone()))
            .maybe_reasoning_effort(effort.map(str::to_owned))
            .build(),
    )
}

// ATIF identifies tools by a single name. Keep declarations and uses aligned
// even when multiple namespaces declare the same local tool.
fn tool_name(namespace: Option<&str>, local: &str) -> String {
    namespace.map_or_else(|| local.to_owned(), |ns| format!("{ns}.{local}"))
}

fn project_arguments(args: &mpx_model::ToolArguments) -> Option<Map<String, Value>> {
    // A free-form input can itself look like an object. Keep the exact text
    // in the input field used by Tool::custom_as_function, including "".
    if !args.is_text() {
        if let Ok(Value::Object(map)) = args.value() {
            return Some(map);
        }
        if args.as_str().is_empty() {
            return None;
        }
    }
    Some(Map::from_iter([("input".into(), args.as_str().into())]))
}

fn project_results(
    results: &[ToolOutput],
    tools_by_name: &mut BTreeMap<String, ToolDefinition>,
    offload: bool,
    media_blobs: &mut BTreeMap<String, OffloadedBlob>,
) -> Result<Vec<OutputContentPart>> {
    let mut output = Vec::new();
    for result in results {
        match result {
            ToolOutput::Content(blocks) => {
                output.extend(
                    blocks
                        .iter()
                        .filter_map(|block| project_output_block(block, offload, media_blobs)),
                );
            }
            ToolOutput::Discovery(tools) => {
                for tool in tools {
                    if let Some(def) = project_tool_definition(tool) {
                        tools_by_name.insert(def.name.clone(), def);
                    }
                }
                // Preserve the actual search result, including an empty list.
                // The final catalog alone cannot say which search found a tool.
                output.push(OutputContentPart::data(Map::from_iter([(
                    "tools".into(),
                    serde_json::to_value(tools)?,
                )])));
            }
        }
    }
    Ok(output)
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
            .name(tool_name(tool.namespace(), name))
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
    block: &Block,
    offload: bool,
    media_blobs: &mut BTreeMap<String, OffloadedBlob>,
) -> Option<ContentPart> {
    match block {
        Block::Text(part) => {
            (!part.text().is_empty()).then(|| ContentPart::text(part.text().to_owned()))
        }
        Block::Refusal(mpx_model::RefusalBlock { text, .. }) => {
            (!text.is_empty()).then(|| ContentPart::text(text.clone()))
        }
        Block::Reasoning(block) => {
            let reasoning = block.content();
            let (text, summary) = reasoning.parts();
            let signature = block.seal().map(seal_signature);
            let (body, summarized) = if !text.is_empty() {
                (Some(text.to_owned()), None)
            } else if !summary.is_empty() {
                (Some(summary.join("\n")), Some(true))
            } else if reasoning.is_redacted() || signature.is_some() {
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
        Block::Json(mpx_model::JsonBlock { value, .. }) => match value {
            Value::Object(map) => Some(ContentPart::data(map.clone())),
            other => Some(ContentPart::text(other.to_string())),
        },
        Block::WebSearchResult(_) => match serde_json::to_value(block).ok()? {
            Value::Object(data) => Some(ContentPart::data(data)),
            _ => None,
        },
        Block::Image(mpx_model::ImageBlock { source, .. })
        | Block::Audio(mpx_model::AudioBlock { source, .. })
        | Block::File(mpx_model::FileBlock { source, .. }) => {
            project_media_source(source, offload, media_blobs).map(ContentPart::media)
        }
        Block::Native(_) if block.is_empty_responses_reasoning_text() => None,
        Block::Native(mpx_model::NativeBlock { json, .. })
            if block.native_compaction().is_none() =>
        {
            Some(ContentPart::text(json.to_string()))
        }
        _ => None,
    }
}

pub(crate) fn project_output_block(
    block: &Block,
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
        modified_fields: cp.modified_fields,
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
            owner,
            file_id,
            media_type,
        } => BlobReference::builder()
            .uri(provider_file_uri(*owner, file_id))
            .media_type(
                media_type
                    .clone()
                    .unwrap_or_else(|| "application/octet-stream".to_owned()),
            )
            .build(),
    };
    Some(MediaSource::builder().blob(blob).build())
}

fn provider_file_uri(owner: Option<mpx_model::FileStore>, file_id: &str) -> String {
    use mpx_model::FileStore;
    let provider = match owner {
        Some(FileStore::OpenAi) => "openai",
        Some(FileStore::Anthropic) => "anthropic",
        Some(FileStore::Gemini) => "gemini",
        _ => "unknown",
    };
    let id = percent_encoding::utf8_percent_encode(file_id, percent_encoding::NON_ALPHANUMERIC);
    format!("mpx-file:{provider}/{id}")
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

fn attach_child(
    parent: &mut TrajectoryWithSteps,
    child: &mut TrajectoryWithSteps,
    reason: &str,
    step: Option<usize>,
    action: Option<String>,
) {
    let mut ancestors = parent
        .trajectory
        .ancestor_trajectory_ids
        .clone()
        .unwrap_or_default();
    ancestors.push(parent.trajectory_id.clone());
    child.trajectory.trajectory_depth = Some(ancestors.len());
    child.trajectory.ancestor_trajectory_ids = Some(ancestors);
    child.trajectory.parent_trajectory_id = Some(parent.trajectory_id.clone());
    child.trajectory.parent_reason = Some(reason.into());
    child.trajectory.parent_step_id = step;
    child.trajectory.parent_action_id = action;
    parent
        .trajectory
        .child_trajectory_ids
        .push(child.trajectory_id.clone());
}

fn resolve_delegation_anchor(
    parents: &mut [ProjectedThread<'_>],
    launches: &[Locator],
    child_trajectory_id: &str,
    graph: &MessageGraph,
) -> (usize, Option<usize>, Option<String>) {
    let mut fallback = None;
    let mut best = None;
    for locator in launches {
        for (idx, parent) in parents.iter().enumerate() {
            for (step_idx, step) in parent.tws.steps.iter().enumerate() {
                if step.source != "agent" {
                    continue;
                }
                if parent.step_call_ids[step_idx].as_deref() == Some(locator.call_id()) {
                    fallback.get_or_insert((idx, step.step_id, None));
                }
                for (pos, location) in parent.action_locations[step_idx].iter().enumerate() {
                    let Some(location) = location else { continue };
                    if !same_launch(graph, location, locator) {
                        continue;
                    }
                    // The same invocation may have different outcomes on two
                    // branches. Prefer a successful result, then exact provenance.
                    let action = &step.actions[pos];
                    let rank = (
                        action.errored != Some(true),
                        action.errored == Some(false) || !action.output.is_empty(),
                        location == locator,
                    );
                    if best.is_none_or(|(previous, _, _, _)| rank > previous) {
                        best = Some((rank, idx, step_idx, pos));
                    }
                }
            }
        }
    }
    if let Some((_, idx, step_idx, pos)) = best {
        let step = &mut parents[idx].tws.steps[step_idx];
        let action = &mut step.actions[pos];
        attach_subagent_canonical(action, child_trajectory_id);
        return (idx, step.step_id, Some(action.action_id.clone()));
    }
    fallback.unwrap_or((0, None, None))
}

fn same_launch(graph: &MessageGraph, a: &Locator, b: &Locator) -> bool {
    if a == b {
        return true;
    }
    // Sibling calls may submit the same prefix. In Delta Mode only the
    // parent's copy of the action is present, with its own call ID.
    if let (
        Locator::Input {
            call: left,
            message,
            block,
        },
        Locator::Input {
            call: right,
            message: other,
            block: other_block,
        },
    ) = (a, b)
    {
        return message == other
            && block == other_block
            && graph
                .submitted_node(left, *message)
                .zip(graph.submitted_node(right, *other))
                .is_some_and(|(a, b)| a.id == b.id);
    }
    false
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
                multi.actions.get_or_insert_default().push(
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

// Compare the normalized graph before ATIF formatting drops distinctions
// such as image detail, JSON scalars versus text, and free-form arguments.
// Capture locations can differ when siblings resubmit the same exchange.
fn common_step_prefix(parent: &[mpx_graph::Step], child: &[mpx_graph::Step]) -> usize {
    parent
        .iter()
        .zip(child)
        .take_while(|(a, b)| {
            a.call_id == b.call_id
                && a.source == b.source
                && a.content == b.content
                && a.extensions.namespace(MPX_CONTEXT_NAMESPACE)
                    == b.extensions.namespace(MPX_CONTEXT_NAMESPACE)
                && a.compaction == b.compaction
                && a.actions.len() == b.actions.len()
                && a.actions
                    .iter()
                    .zip(&b.actions)
                    .all(|(x, y)| same_action(x, y))
        })
        .count()
}

fn same_action(a: &mpx_graph::Action, b: &mpx_graph::Action) -> bool {
    a.action_id == b.action_id
        && a.executor == b.executor
        && a.name == b.name
        && (a.arguments == b.arguments
            || (!a.arguments.is_text()
                && !b.arguments.is_text()
                && matches!((a.arguments.value(),b.arguments.value()),(Ok(x),Ok(y)) if x == y)))
        && a.results == b.results
        && a.errored == b.errored
        && a.approval == b.approval
        && a.start_time_ns == b.start_time_ns
        && a.end_time_ns == b.end_time_ns
        && a.extensions == b.extensions
}

fn is_retry(
    trunk: &ProjectedThread<'_>,
    branch: &ProjectedThread<'_>,
    shared: usize,
    graph: &MessageGraph,
) -> bool {
    let Some((last, tail)) = branch.tws.steps[shared..].split_last() else {
        return false;
    };
    if last.source != "agent" {
        return false;
    }
    let Some(other) = trunk.tws.steps.get(shared) else {
        return false;
    };
    if tail.is_empty() {
        // Additional input before the new answer changes the request.
        return other.source == "agent" && trunk.step_call_ids[shared].is_some();
    }
    // A retried first call after a reset has its own compaction marker
    // (and possibly retained prompts). Keep the marker's call evidence,
    // but classify identical submissions as a single retried reply.
    let Some(marker) = tail.first().filter(|s| s.compaction.is_some()) else {
        return false;
    };
    let path =
        |thread: &ProjectedThread<'_>| graph.call_path(thread.step_call_ids[shared].as_deref()?);
    marker.compaction == other.compaction
        && branch.step_call_ids.last() == Some(&branch.step_call_ids[shared])
        && path(trunk).zip(path(branch)).is_some_and(|(a, b)| {
            a.tip == b.tip && a.envelope.continuation_key() == b.envelope.continuation_key()
        })
}

fn is_interrupted_attempt(branch: &ProjectedThread<'_>, shared: usize) -> bool {
    branch.tws.steps.len() > shared
        && branch.tws.steps.last().is_some_and(|step| {
            step.source == "agent" && step.stop_reason.as_deref() == Some("cancelled")
        })
}

fn delegation_depth(mut thread: Thread<'_>) -> usize {
    let mut depth = 0;
    while let Some(delegation) = thread.delegation() {
        depth += 1;
        thread = delegation.parent;
    }
    depth
}

// A branch name derives from its allocated trunk name. When a previous
// session claims a name, replay the same allocation order in the session's
// own namespace to translate extension targets, including branch suffixes.
struct SessionIds<'a> {
    document: &'a mut HashSet<String>,
    local: Option<HashSet<String>>,
    remapped: HashMap<String, String>,
}

impl<'a> SessionIds<'a> {
    fn new(document: &'a mut HashSet<String>, extensions: &[ExtensionRecord]) -> Self {
        let translate =
            !document.is_empty() && extensions.iter().any(|e| e.trajectory_id.is_some());
        Self {
            document,
            local: translate.then(HashSet::new),
            remapped: HashMap::new(),
        }
    }

    fn allocate(&mut self, preferred: &str, standalone: Option<&str>) -> (String, Option<String>) {
        let id = allocate_unique_id(preferred, self.document);
        let local = self.local.as_mut().map(|used| {
            let original = allocate_unique_id(standalone.unwrap_or(preferred), used);
            if original != id {
                self.remapped.insert(original.clone(), id.clone());
            }
            original
        });
        (id, local)
    }

    fn branch(&mut self, trunk: &str, local_trunk: Option<&str>, suffix: &str) -> String {
        let standalone = local_trunk.map(|id| format!("{id}{suffix}"));
        self.allocate(&format!("{trunk}{suffix}"), standalone.as_deref())
            .0
    }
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

pub(super) fn prune_turn_directory(tws: &mut TrajectoryWithSteps) {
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
