//! Projection from [`mpx_graph::CallRecord`] and [`mpx_graph::MessageGraph`] sessions
//! into ATIF v2.0 `events` documents (`.atif-e.jsonl`, RFC 0004).

use std::collections::{BTreeMap, HashMap, HashSet};

use bon::Builder;
use mpx_graph::{CallMetrics, CallOutcome, CallRecord, ThreadRole};
use mpx_protocol::{ContentBlock, Extensions, Role};
use serde_json::{Map, Value};

use crate::Result;

use super::{
    ErrorInfo,
    io::format_timestamp_ns,
    project::{
        ProjectOptions, SessionInput, build_step_metrics, executor_str, map_stop_reason,
        parse_user_agent, project_content_block, project_output_block, project_sessions,
        project_tool_definition,
    },
    truncate::TruncationConfig,
    wire::{
        Action, AgentMetadata, AtifEventsDocument, ContentPart, DocumentMeta, DocumentType,
        EventBranch, EventRecord, ModelMetadata, OutputContentPart, SCHEMA_VERSION, SessionPatch,
        Step, TrajectoryEvent, TrajectoryPatch,
    },
};

pub(super) const MPX_EVENT_NAMESPACE: &str = "mpx.event";

/// Options controlling `CallRecord` / `MessageGraph` -> ATIF v2.0 `events` emission.
#[derive(Debug, Clone, PartialEq, Eq, Builder)]
pub struct EventsOptions {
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

const EPOCH_TIMESTAMP: &str = "1970-01-01T00:00:00Z";

/// Projects a single [`CallRecord`] into an ordered sequence of ATIF v2.0 `EventRecord`s.
///
/// Emits:
/// 1. A `{ trajectory }` metadata/config patch (agent, model, tools, and delegated parent lineage)
/// 2. Prompt history `{ step }` / `{ action }` events from `record.request.messages`
/// 3. The assistant response `{ step }` (or error/cancelled step) from `record.outcome`
///
/// Event IDs follow RFC 0004's 1-to-K fan-out convention (`"<call_id>#1"`, ..., `"<call_id>"`
/// last) so later references to `<call_id>` resolve cleanly.
///
/// # Errors
/// Returns an error if timestamp formatting fails.
#[allow(clippy::too_many_lines)]
pub fn project_call_record_events(
    session_id: Option<&str>,
    trajectory_id: &str,
    record: &CallRecord,
    enrichment: Option<&CallMetrics>,
    options: &EventsOptions,
) -> Result<Vec<EventRecord>> {
    let _ = options;
    let raw_start_ts = enrichment
        .and_then(|e| e.started_at_ns)
        .filter(|&ns| ns != 0)
        .map(format_timestamp_ns)
        .transpose()?;
    let raw_end_ts = enrichment
        .and_then(|e| e.observed_at_ns)
        .filter(|&ns| ns != 0)
        .map(format_timestamp_ns)
        .transpose()?;
    let start_ts = raw_start_ts
        .clone()
        .or_else(|| raw_end_ts.clone())
        .unwrap_or_else(|| EPOCH_TIMESTAMP.to_owned());
    let end_ts = raw_end_ts.clone().unwrap_or_else(|| start_ts.clone());

    let mut raw_events: Vec<TrajectoryEvent> = Vec::new();
    let mut media_blobs = BTreeMap::new();

    // 1. Trajectory metadata/config patch.
    let (agent_name, agent_version) = record
        .user_agent
        .as_deref()
        .and_then(parse_user_agent)
        .map_or((None, None), |(n, v)| {
            (Some(n.to_owned()), Some(v.to_owned()))
        });
    let model_name = (!record.request.model.is_empty()).then(|| record.request.model.clone());
    let provider = enrichment.and_then(|e| e.provider.clone());
    let model = (model_name.is_some() || provider.is_some()).then(|| {
        ModelMetadata::builder()
            .maybe_name(model_name)
            .maybe_provider(provider)
            .build()
    });
    let tools = record
        .request
        .tools
        .iter()
        .filter_map(project_tool_definition)
        .collect::<Vec<_>>();
    let (parent_trajectory_id, parent_reason) = match record.thread.as_ref().map(|t| &t.role) {
        Some(ThreadRole::Delegated { parent }) => {
            (Some(parent.clone()), Some("subagent".to_owned()))
        }
        _ => (None, None),
    };
    let agent = AgentMetadata::builder()
        .name(agent_name.unwrap_or_else(|| "unknown".to_owned()))
        .maybe_version(agent_version)
        .maybe_model(model)
        .tools(tools)
        .build();
    raw_events.push(
        TrajectoryEvent::builder()
            .event_id(String::new())
            .timestamp(start_ts.clone())
            .trajectory(
                TrajectoryPatch::builder()
                    .maybe_parent_trajectory_id(parent_trajectory_id)
                    .maybe_parent_reason(parent_reason)
                    .agent(agent)
                    .build(),
            )
            .build(),
    );

    // 2. Prompt history messages (`record.request.messages`).
    let mut declared_actions: HashSet<String> = HashSet::new();
    for msg in &record.request.messages {
        match msg.role.value().copied() {
            Some(Role::Assistant) => {
                let mut content = Vec::new();
                let mut actions = Vec::new();
                for block in &msg.content {
                    if let ContentBlock::ToolCall {
                        id,
                        name,
                        arguments,
                        executor,
                        ..
                    } = block
                    {
                        let aid = id.as_str().to_owned();
                        declared_actions.insert(aid.clone());
                        content.push(ContentPart::action(aid.clone()));
                        actions.push(
                            Action::builder()
                                .action_id(aid)
                                .action_type("tool")
                                .executor(executor_str(*executor))
                                .name(name.clone())
                                .maybe_arguments(parse_arguments_map(arguments.as_str()))
                                .build(),
                        );
                    } else if let Some(cp) = project_content_block(block, false, &mut media_blobs) {
                        content.push(cp);
                    }
                }
                if !content.is_empty() || !actions.is_empty() {
                    raw_events.push(
                        TrajectoryEvent::builder()
                            .event_id(String::new())
                            .timestamp(start_ts.clone())
                            .step(
                                Step::builder()
                                    .source("agent")
                                    .content(content)
                                    .actions(actions)
                                    .build(),
                            )
                            .build(),
                    );
                }
            }
            other => {
                let source = if matches!(other, Some(Role::System)) {
                    "system"
                } else {
                    "user"
                };
                let mut remaining_content = Vec::new();
                for block in &msg.content {
                    if let ContentBlock::ToolResult {
                        call_id,
                        name,
                        content,
                        is_error,
                        ..
                    } = block
                    {
                        let output: Vec<OutputContentPart> = content
                            .iter()
                            .filter_map(|b| project_output_block(b, false, &mut media_blobs))
                            .collect();
                        let aid = call_id.as_str().to_owned();
                        let is_known = declared_actions.contains(&aid);
                        let mut act = Action::builder()
                            .action_id(aid)
                            .output(output)
                            .maybe_errored(*is_error)
                            .build();
                        if !is_known {
                            act.action_type = Some("tool".to_owned());
                            act.name =
                                Some(name.clone().unwrap_or_else(|| "observation".to_owned()));
                        }
                        raw_events.push(
                            TrajectoryEvent::builder()
                                .event_id(String::new())
                                .timestamp(start_ts.clone())
                                .action(act)
                                .build(),
                        );
                    } else if let Some(cp) = project_content_block(block, false, &mut media_blobs) {
                        remaining_content.push(cp);
                    }
                }
                if !remaining_content.is_empty() {
                    raw_events.push(
                        TrajectoryEvent::builder()
                            .event_id(String::new())
                            .timestamp(start_ts.clone())
                            .step(
                                Step::builder()
                                    .source(source)
                                    .content(remaining_content)
                                    .build(),
                            )
                            .build(),
                    );
                }
            }
        }
    }

    // 3. Outcome reply / error step.
    let (response, outcome_error, forced_stop) = match &record.outcome {
        CallOutcome::Complete { response, .. } => (Some(response), None, None),
        CallOutcome::Interrupted { partial, error } => {
            (partial.as_ref(), error.as_ref(), Some("cancelled"))
        }
        CallOutcome::Error { error } => (None, Some(error), Some("errored")),
        _ => (None, None, None),
    };

    let mut reply_content = Vec::new();
    let mut reply_actions = Vec::new();
    if let Some(resp) = response {
        for block in &resp.content {
            if let ContentBlock::ToolCall {
                id,
                name,
                arguments,
                executor,
                ..
            } = block
            {
                let aid = id.as_str().to_owned();
                reply_content.push(ContentPart::action(aid.clone()));
                reply_actions.push(
                    Action::builder()
                        .action_id(aid)
                        .action_type("tool")
                        .executor(executor_str(*executor))
                        .name(name.clone())
                        .maybe_arguments(parse_arguments_map(arguments.as_str()))
                        .build(),
                );
            } else if let Some(cp) = project_content_block(block, false, &mut media_blobs) {
                reply_content.push(cp);
            }
        }
    }

    let metrics = build_step_metrics(response.map(|r| &r.usage), response, enrichment);
    let stop_reason = forced_stop.map(str::to_owned).or_else(|| {
        response
            .map(|r| map_stop_reason(&r.stop_reason))
            .or_else(|| (!reply_actions.is_empty()).then(|| "tools".to_owned()))
    });
    let error_info = outcome_error.map(|e| {
        ErrorInfo::builder()
            .maybe_code(e.code.clone())
            .message(e.message.clone())
            .build()
    });
    let response_id = response.and_then(|r| (!r.id.is_empty()).then(|| r.id.clone()));

    raw_events.push(
        TrajectoryEvent::builder()
            .event_id(String::new())
            .timestamp(end_ts)
            .maybe_response_id(response_id)
            .step(
                Step::builder()
                    .source("agent")
                    .maybe_start_time(raw_start_ts)
                    .maybe_end_time(raw_end_ts)
                    .content(reply_content)
                    .actions(reply_actions)
                    .maybe_error(error_info)
                    .maybe_stop_reason(stop_reason)
                    .maybe_metrics(metrics)
                    .build(),
            )
            .build(),
    );

    // Assign 1-to-K fan-out event IDs (`<call_id>#1` .. `<call_id>#(K-1)`, bare `<call_id>` last).
    let total = raw_events.len();
    let mut records = Vec::with_capacity(total);
    for (idx, mut ev) in raw_events.into_iter().enumerate() {
        ev.event_id = if idx + 1 == total {
            record.id.clone()
        } else {
            format!("{}#{}", record.id, idx + 1)
        };
        records.push(
            EventRecord::builder()
                .maybe_session_id(session_id.map(str::to_owned))
                .trajectory_id(trajectory_id.to_owned())
                .event(ev)
                .build(),
        );
    }
    Ok(records)
}

/// Projects one or more MPX sessions (`MessageGraph` + enrichment) into an ATIF v2.0 `events`
/// document (`.atif-e.jsonl`) that round-trips through [`super::consolidate_events`].
///
/// Rewind/retry branches are emitted before the winning trunk suffix using explicit
/// `event.branch` jumps (`after_event_id`) so consolidation reconstructs both the winning trunk
/// and off-trunk Delta branches without duplicating shared prefixes.
///
/// # Errors
/// Returns an error if projection or timestamp formatting fails.
#[allow(clippy::too_many_lines)]
pub fn project_session_events(
    inputs: &[SessionInput<'_>],
    options: &EventsOptions,
) -> Result<AtifEventsDocument> {
    let proj_opts = ProjectOptions::builder()
        .delta_mode(false)
        .include_manifest(false)
        .include_evidence_extensions(options.include_evidence_extensions)
        .truncation(TruncationConfig::disabled())
        .maybe_create_time(options.create_time.clone())
        .build();
    let (trajs_doc, _) = project_sessions(inputs, &proj_opts)?;

    // Group sibling rewind/retry branches back under their parent trunk so we emit a single
    // branching event stream per logical trajectory, while delegated subagents remain distinct
    // trajectories with `parent_*` lineage patches.
    let mut children_by_trunk: HashMap<String, Vec<usize>> = HashMap::new();
    let mut is_rewind_child: HashSet<usize> = HashSet::new();
    for (idx, tws) in trajs_doc.trajectories.iter().enumerate() {
        if matches!(
            tws.trajectory.parent_reason.as_deref(),
            Some("rewind" | "retry")
        ) && let Some(pid) = &tws.trajectory.parent_trajectory_id
        {
            children_by_trunk.entry(pid.clone()).or_default().push(idx);
            is_rewind_child.insert(idx);
        }
    }

    let mut events: Vec<EventRecord> = Vec::new();
    let mut seq: u64 = 0;

    // Track per-trajectory `step_id -> last event_id` so delegated children can anchor
    // `parent_event_id` if needed.
    let mut step_event_id: HashMap<(String, usize), String> = HashMap::new();

    for (idx, tws) in trajs_doc.trajectories.iter().enumerate() {
        if is_rewind_child.contains(&idx) {
            continue;
        }
        let tid = &tws.trajectory_id;
        let sid = tws.session_id.as_deref();
        let mut ev_counter: usize = 0;
        let mut next_id = |prefix: &str| {
            ev_counter += 1;
            format!("{prefix}-{ev_counter}")
        };

        // 1. Trajectory header patch.
        let parent_event_id = tws
            .trajectory
            .parent_trajectory_id
            .as_ref()
            .zip(tws.trajectory.parent_step_id)
            .and_then(|(pid, pstep)| step_event_id.get(&(pid.clone(), pstep)).cloned());
        let header_ts = tws
            .trajectory
            .start_time
            .clone()
            .or_else(|| tws.trajectory.end_time.clone())
            .or_else(|| options.create_time.clone())
            .unwrap_or_else(|| EPOCH_TIMESTAMP.to_owned());
        let mut last_ts = header_ts.clone();
        seq += 1;
        events.push(
            EventRecord::builder()
                .maybe_session_id(sid.map(str::to_owned))
                .trajectory_id(tid.clone())
                .event(
                    TrajectoryEvent::builder()
                        .event_id(next_id("ev"))
                        .seq(seq)
                        .timestamp(header_ts)
                        .trajectory(
                            TrajectoryPatch::builder()
                                .maybe_parent_trajectory_id(
                                    tws.trajectory.parent_trajectory_id.clone(),
                                )
                                .maybe_parent_reason(tws.trajectory.parent_reason.clone())
                                .maybe_parent_event_id(parent_event_id)
                                .maybe_parent_action_id(tws.trajectory.parent_action_id.clone())
                                .maybe_title(tws.trajectory.title.clone())
                                .maybe_agent(tws.trajectory.agent.clone())
                                .environments(tws.trajectory.environments.clone())
                                .tags(tws.trajectory.tags.clone())
                                .maybe_notes(tws.trajectory.notes.clone())
                                .extensions(tws.trajectory.extensions.clone())
                                .build(),
                        )
                        .build(),
                )
                .build(),
        );

        // Collect rewind/retry sibling branches sorted by ascending divergence point.
        let mut branches: Vec<(usize, &super::wire::TrajectoryWithSteps)> = children_by_trunk
            .get(tid)
            .into_iter()
            .flatten()
            .map(|&bidx| {
                let branch = &trajs_doc.trajectories[bidx];
                let shared = branch.trajectory.parent_step_id.unwrap_or(0);
                (shared, branch)
            })
            .filter(|(shared, branch)| *shared < branch.steps.len())
            .collect();
        branches.sort_by_key(|(shared, _)| *shared);

        // Emit trunk prefix steps interleaved with displaced branches, finishing on the winning trunk.
        let mut emitted_trunk = 0_usize;
        let mut trunk_step_last_ev: Vec<String> = Vec::with_capacity(tws.steps.len());
        let mut pending_trunk_branch: Option<EventBranch> = None;

        for (shared_prefix, branch) in &branches {
            // Advance trunk up to `shared_prefix`.
            while emitted_trunk < *shared_prefix && emitted_trunk < tws.steps.len() {
                let step = &tws.steps[emitted_trunk];
                let branch_jump = pending_trunk_branch.take();
                let last_eid = emit_step_events(
                    &mut events,
                    &mut seq,
                    &mut next_id,
                    &mut last_ts,
                    sid,
                    tid,
                    step,
                    branch_jump,
                    &mut trunk_step_last_ev,
                );
                if let Some(step_id) = step.step_id {
                    step_event_id.insert((tid.clone(), step_id), last_eid);
                }
                emitted_trunk += 1;
            }

            let fork_after = shared_prefix
                .checked_sub(1)
                .and_then(|i| trunk_step_last_ev.get(i).cloned());

            // Emit the displaced branch's diverging tail.
            let mut branch_first_jump = pending_trunk_branch.take();
            let mut branch_step_last_ev = trunk_step_last_ev[..*shared_prefix].to_vec();
            for step in branch.steps.iter().skip(*shared_prefix) {
                let jump = branch_first_jump.take();
                emit_step_events(
                    &mut events,
                    &mut seq,
                    &mut next_id,
                    &mut last_ts,
                    sid,
                    tid,
                    step,
                    jump,
                    &mut branch_step_last_ev,
                );
            }

            // Next trunk step (or next branch) must jump back to `fork_after`, displacing this branch.
            pending_trunk_branch = Some(
                EventBranch::builder()
                    .maybe_after_event_id(fork_after)
                    .maybe_reason(branch.trajectory.parent_reason.clone())
                    .build(),
            );
        }

        // Emit remaining winning trunk steps.
        while emitted_trunk < tws.steps.len() {
            let step = &tws.steps[emitted_trunk];
            let branch_jump = pending_trunk_branch.take();
            let last_eid = emit_step_events(
                &mut events,
                &mut seq,
                &mut next_id,
                &mut last_ts,
                sid,
                tid,
                step,
                branch_jump,
                &mut trunk_step_last_ev,
            );
            if let Some(step_id) = step.step_id {
                step_event_id.insert((tid.clone(), step_id), last_eid);
            }
            emitted_trunk += 1;
        }

        // Terminal trajectory status patch.
        if let Some(status) = &tws.trajectory.status {
            seq += 1;
            let end_ts = tws
                .trajectory
                .end_time
                .clone()
                .unwrap_or_else(|| last_ts.clone());
            events.push(
                EventRecord::builder()
                    .maybe_session_id(sid.map(str::to_owned))
                    .trajectory_id(tid.clone())
                    .event(
                        TrajectoryEvent::builder()
                            .event_id(next_id("ev"))
                            .seq(seq)
                            .timestamp(end_ts)
                            .trajectory(
                                TrajectoryPatch::builder()
                                    .status(status.clone())
                                    .maybe_error(tws.trajectory.error.clone())
                                    .build(),
                            )
                            .build(),
                    )
                    .build(),
            );
        }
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
            seq += 1;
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

#[allow(clippy::too_many_arguments)]
fn emit_step_events(
    events: &mut Vec<EventRecord>,
    seq: &mut u64,
    next_id: &mut impl FnMut(&str) -> String,
    last_ts: &mut String,
    session_id: Option<&str>,
    trajectory_id: &str,
    step: &Step,
    branch: Option<EventBranch>,
    step_events: &mut Vec<String>,
) -> String {
    let mut step_payload = step.clone();
    step_payload.step_id = None;
    step_payload.event_ids.clear();
    step_payload.original_trajectory_id = None;
    step_payload.original_trajectory_reason = None;
    if let Some(compaction) = &mut step_payload.compaction {
        let event_at = |step_id: Option<usize>| {
            let index = step_id?.checked_sub(1)?;
            step_events.get(index).cloned()
        };
        compaction.event_id_start = event_at(compaction.step_id_start.take());
        compaction.event_id_end = event_at(compaction.step_id_end.take());
    }

    // Split action outputs into separate `{ action }` update events so the stream mirrors
    // runtime capture (invocation in `{ step }`, result in `{ action }`).
    let mut deferred_outputs: Vec<Action> = Vec::new();
    for act in &mut step_payload.actions {
        act.event_ids.clear();
        if !act.output.is_empty() || act.errored.is_some() || act.error.is_some() {
            deferred_outputs.push(
                Action::builder()
                    .action_id(act.action_id.clone())
                    .output(std::mem::take(&mut act.output))
                    .maybe_errored(act.errored.take())
                    .maybe_error(act.error.take())
                    .maybe_end_time(act.end_time.take())
                    .build(),
            );
        }
    }

    let step_ts = step
        .start_time
        .clone()
        .or_else(|| step.end_time.clone())
        .unwrap_or_else(|| last_ts.clone());
    last_ts.clone_from(&step_ts);
    let response_id = step.metrics.as_ref().and_then(|m| m.response_id.clone());
    let mut extensions = Extensions::new();
    if step.source == "agent" {
        extensions.insert_namespace(
            MPX_EVENT_NAMESPACE,
            Map::from_iter([("complete_step".to_owned(), Value::Bool(true))]),
        );
    }

    *seq += 1;
    let step_eid = next_id("ev");
    events.push(
        EventRecord::builder()
            .maybe_session_id(session_id.map(str::to_owned))
            .trajectory_id(trajectory_id.to_owned())
            .event(
                TrajectoryEvent::builder()
                    .event_id(step_eid.clone())
                    .maybe_branch(branch)
                    .seq(*seq)
                    .timestamp(step_ts)
                    .maybe_response_id(response_id)
                    .step(step_payload)
                    .extensions(extensions)
                    .build(),
            )
            .build(),
    );

    let mut last_eid = step_eid;
    let action_ts = step
        .end_time
        .clone()
        .or_else(|| step.start_time.clone())
        .unwrap_or_else(|| last_ts.clone());
    if !deferred_outputs.is_empty() {
        last_ts.clone_from(&action_ts);
    }
    for out_action in deferred_outputs {
        let action_ts = out_action
            .end_time
            .clone()
            .unwrap_or_else(|| action_ts.clone());
        last_ts.clone_from(&action_ts);
        *seq += 1;
        let act_eid = next_id("ev");
        events.push(
            EventRecord::builder()
                .maybe_session_id(session_id.map(str::to_owned))
                .trajectory_id(trajectory_id.to_owned())
                .event(
                    TrajectoryEvent::builder()
                        .event_id(act_eid.clone())
                        .seq(*seq)
                        .timestamp(action_ts.clone())
                        .action(out_action)
                        .build(),
                )
                .build(),
        );
        last_eid = act_eid;
    }

    step_events.push(last_eid.clone());
    last_eid
}

fn parse_arguments_map(raw: &str) -> Option<Map<String, Value>> {
    if raw.is_empty() {
        return None;
    }
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw) {
        Some(map)
    } else {
        let mut map = Map::new();
        map.insert("input".to_owned(), Value::String(raw.to_owned()));
        Some(map)
    }
}
