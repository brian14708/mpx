//! Resolve external identities against exact captured calls and reply blocks.
use crate::{
    Annotation, ApprovalInfo, CallMetrics, Event, Fact, Locator, MessageGraph, ObservedCall, Step,
    StepSource,
    agents::{
        Interpreted, ObservationKind, ObservationLinks, deduplicate_matched_events, interpret_event,
    },
};
use mpx_protocol::ContentBlock;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Measured execution interval, in Unix nanoseconds.
#[serde_with::skip_serializing_none]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Timing {
    /// First observed instant.
    #[serde(default)]
    pub start_ns: Option<u64>,
    /// Completion instant.
    #[serde(default)]
    pub end_ns: Option<u64>,
}

impl Timing {
    /// Merge non-empty bounds from `incoming`, preserving existing bounds when
    /// `incoming` omits them.
    pub const fn merge(&mut self, incoming: Self) {
        if incoming.start_ns.is_some() {
            self.start_ns = incoming.start_ns;
        }
        if incoming.end_ns.is_some() {
            self.end_ns = incoming.end_ns;
        }
    }
}

/// A verified interaction in one projected history.
#[derive(Debug)]
pub struct Turn {
    id: String,
    timing: Timing,
    steps: Vec<Step>,
}

impl Turn {
    /// Native interaction identity.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Interaction timing, if reported by the agent.
    #[must_use]
    pub const fn timing(&self) -> Timing {
        self.timing
    }

    /// Member steps in their original order.
    #[must_use]
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
}

/// Summary over the graph's runtime observations.
#[derive(Default, Clone, Copy, Debug)]
pub struct AnnotationStats {
    /// Evidence matched to an entity.
    pub matched: usize,
    /// Remaining evidence, including unsupported and ambiguous events.
    pub unresolved: usize,
}

#[derive(Debug, Default)]
pub(crate) struct Annotations {
    calls: HashMap<String, Facts>,
    actions: HashMap<String, HashMap<usize, Facts>>,
    turns: HashMap<String, Timing>,
    pub(crate) metrics: BTreeMap<String, CallMetrics>,
    pub(crate) unresolved: Vec<usize>,
}

#[derive(Default, Debug)]
struct Facts {
    timing: Timing,
    turn: Option<String>,
    approval: Option<Box<ApprovalInfo>>,
    extra: mpx_protocol::Extensions,
    events: Vec<usize>,
    failed: Option<bool>,
    usage: Option<Box<mpx_protocol::Usage>>,
}

impl Facts {
    fn observe(&mut self, obs: &Interpreted<'_>, mirrored_span: bool) {
        self.events.push(obs.index);
        match &obs.observation {
            ObservationKind::Inference {
                timing,
                usage,
                failed,
            } => {
                if !mirrored_span {
                    self.timing.merge(*timing);
                }
                self.failed = self.failed.max(*failed);
                if let Some(u) = usage {
                    self.usage.get_or_insert_default().apply_update(u);
                }
            }
            ObservationKind::Tool { timing, failed } => {
                if !mirrored_span {
                    self.timing.merge(*timing);
                }
                self.failed = self.failed.max(*failed);
            }
            ObservationKind::Decision { approval } => {
                self.approval = Some(approval.clone());
            }
            ObservationKind::Turn { .. } | ObservationKind::Context => {}
        }
    }
}

type Span = ([u8; 16], [u8; 8]);
#[derive(Hash, Eq, PartialEq, Clone, Copy, Debug)]
enum Link<'a> {
    Call(&'a str),
    Tool(&'a str),
    Block(&'a str, usize),
    Client(&'a str),
    Request(&'a str),
    Response(&'a str),
    Span(Span),
}

#[derive(Clone, Copy, Eq, PartialEq, Debug)]
struct Target<'a> {
    call: &'a str,
    block: Option<usize>,
    agent: Option<&'a str>,
    thread: Option<&'a str>,
}

type Bindings<'a> = HashMap<Link<'a>, Vec<Target<'a>>>;

fn bind<'a>(
    calls: &'a [ObservedCall<'_>],
    graph: &'a MessageGraph,
    out: &mut Annotations,
) -> Bindings<'a> {
    let events = graph.events();
    let direct = events
        .iter()
        .any(|e| e.annotation.is_some() || e.attributes.contains_key("mpx.call_id"));
    let mut links = Bindings::with_capacity(if events.is_empty() { 0 } else { calls.len() });
    // Observations are built in graph order. Header turns also work
    // when telemetry is disabled, without building a correlation index.
    for (call, path) in calls.iter().zip(graph.calls()) {
        let call_links = &path.envelope.links;
        if let Some(id) = call_links.turn_id.as_deref().filter(|s| !s.is_empty()) {
            out.calls.entry(call.id.into()).or_default().turn = Some(id.into());
        }
        if events.is_empty() {
            continue;
        }
        let target = Target {
            call: call.id,
            block: None,
            agent: call.agent,
            thread: call
                .thread
                .as_ref()
                .map(|t| t.id.split_once(':').map_or(t.id.as_str(), |(_, id)| id)),
        };
        let mut add = |link| links.entry(link).or_default().push(target);
        if direct {
            add(Link::Call(call.id));
        }
        if let Some(id) = call.response_id {
            add(Link::Response(id));
        }
        if let Some(id) = call_links.request_id.as_deref() {
            add(Link::Request(id));
        }
        if let Some(id) = call_links.client_request_id.as_deref() {
            add(Link::Client(id));
        }
        if let Some(span) = call_links
            .trace
            .and_then(|t| Some((t.trace_id, t.parent_span_id?)))
        {
            add(Link::Span(span));
        }
        if let Some(reply) = &call.reply {
            for (i, block) in reply.content.iter().enumerate() {
                if let ContentBlock::ToolCall { id, .. } = block {
                    let action = Target {
                        block: Some(i),
                        ..target
                    };
                    if direct {
                        links
                            .entry(Link::Block(call.id, i))
                            .or_default()
                            .push(action);
                    }
                    if !id.as_str().is_empty() {
                        links
                            .entry(Link::Tool(id.as_str()))
                            .or_default()
                            .push(action);
                    }
                }
            }
        }
    }
    links
}

fn span(e: &Event) -> Option<Span> {
    let t = e.trace?;
    Some((t.trace_id, t.span_id?))
}

// A conflicting mapping stays ambiguous regardless of delivery order.
fn record_unique<T: Eq>(map: &mut HashMap<Span, Option<T>>, id: Span, value: T) {
    map.entry(id)
        .and_modify(|old| {
            if old.as_ref() != Some(&value) {
                *old = None;
            }
        })
        .or_insert(Some(value));
}

// Resolve each span ancestry once, including cycles and missing parents.
fn inherit(
    map: &mut HashMap<Span, Option<&str>>,
    parents: &HashMap<Span, Option<Span>>,
    start: Span,
) {
    let mut path = Vec::new();
    let mut key = start;
    while !map.contains_key(&key) {
        map.insert(key, None);
        path.push(key);
        let Some(Some(next)) = parents.get(&key) else {
            return;
        };
        key = *next;
    }
    let turn = map[&key];
    for id in path {
        map.insert(id, turn);
    }
}

fn lookup<'a>(
    bindings: &Bindings<'a>,
    e: &Event,
    agent: Option<&str>,
    obs_links: &ObservationLinks,
    kind: &ObservationKind,
) -> Option<Target<'a>> {
    let direct = obs_links.call_id.as_deref();
    let action = matches!(
        kind,
        ObservationKind::Tool { .. } | ObservationKind::Decision { .. }
    ) || (matches!(kind, ObservationKind::Context)
        && obs_links.tool_call_id.is_some());
    let keys = [
        obs_links.client_request_id.as_deref().map(Link::Client),
        obs_links.request_id.as_deref().map(Link::Request),
        obs_links.response_id.as_deref().map(Link::Response),
        direct.map(Link::Call),
        span(e).map(Link::Span),
    ];
    // Every recognized identity must agree. A shared tool ID can still
    // identify one block when another key narrows the owning call.
    let constraints = keys.map(|key| bindings.get(&key?));
    let candidates = if action {
        bindings.get(&Link::Tool(obs_links.tool_call_id.as_deref()?))?
    } else {
        constraints
            .iter()
            .flatten()
            .copied()
            .min_by_key(|v| v.len())?
    };
    let mut matches = candidates.iter().filter(|t| {
        agent.is_none_or(|a| a == "mpx" || t.agent.is_none_or(|b| b == a))
            && obs_links
                .thread_id
                .as_deref()
                .is_none_or(|a| t.thread.is_none_or(|b| a == b))
            && direct.is_none_or(|id| t.call == id)
            && constraints.iter().flatten().all(|group| {
                std::ptr::eq(*group, candidates) || group.iter().any(|other| other.call == t.call)
            })
    });
    let target = *matches.next()?;
    matches.next().is_none().then_some(target)
}

fn attributes_compatible(
    log_attrs: &BTreeMap<String, Value>,
    span_attrs: &BTreeMap<String, Value>,
) -> bool {
    log_attrs
        .iter()
        .all(|(k, v)| span_attrs.get(k).is_none_or(|sv| sv == v))
}

impl Annotations {
    pub(crate) fn events_for(&self, call: &str, block: Option<usize>) -> &[usize] {
        let facts = block.map_or_else(
            || self.calls.get(call),
            |index| self.actions.get(call)?.get(&index),
        );
        facts.map_or(&[], |f| f.events.as_slice())
    }

    fn direct(
        &mut self,
        index: usize,
        target: &Locator,
        fact: &Fact,
        links: &Bindings<'_>,
    ) -> Option<()> {
        let link = match target {
            Locator::Call { call: id }
            | Locator::Reply {
                call: id,
                block: None,
            } => Link::Call(id),
            Locator::Reply {
                call,
                block: Some(i),
            } => Link::Block(call, *i),
            Locator::Input { .. } => return None,
        };
        let [target] = links.get(&link)?.as_slice() else {
            return None;
        };
        let f = if let Some(i) = target.block {
            self.actions
                .entry(target.call.into())
                .or_default()
                .entry(i)
                .or_default()
        } else {
            self.calls.entry(target.call.into()).or_default()
        };
        match fact {
            Fact::TurnMembership(id) if target.block.is_none() && !id.is_empty() => {
                if f.turn.as_ref().is_some_and(|v| v != id) {
                    return None;
                }
                f.turn = Some(id.clone());
            }
            Fact::Timing(t) => f.timing.merge(*t),
            Fact::Success(ok) if target.block.is_some() => f.failed = f.failed.max(Some(!ok)),
            Fact::Approval(a) if target.block.is_some() => f.approval = Some(Box::new(a.clone())),
            Fact::Usage(u) if target.block.is_none() => {
                f.usage.get_or_insert_default().apply_update(u);
            }
            Fact::Metrics(m) if target.block.is_none() => {
                self.metrics.entry(target.call.into()).or_default().merge(m);
            }
            Fact::Extension(x) => f.extra.merge_from(x),
            _ => return None,
        }
        f.events.push(index);
        Some(())
    }

    fn apply_observation<'a>(
        &mut self,
        obs: &Interpreted<'a>,
        mirrored_span: bool,
        links: &Bindings<'_>,
        turns: &HashMap<Span, Option<&'a str>>,
        membership: &mut Vec<(usize, String)>,
    ) {
        let i = obs.index;
        let e = obs.event;
        let obs_links = &obs.links;
        let observation = &obs.observation;
        let inherited = span(e).and_then(|id| turns.get(&id).copied());
        if obs_links.turn_id.is_some() && inherited == Some(None) {
            self.unresolved.push(i);
            return;
        }
        let turn = obs_links.turn_id.as_deref().or_else(|| inherited.flatten());
        let matched = lookup(links, e, obs.agent, obs_links, observation);
        let Some(target) = matched else {
            if let Some(id) = turn
                && obs_links.call_id.is_none()
                && matches!(
                    observation,
                    ObservationKind::Turn { .. } | ObservationKind::Context
                )
                && obs_links.tool_call_id.is_none()
            {
                if let ObservationKind::Turn { timing } = observation
                    && !mirrored_span
                {
                    self.turns.entry(id.to_owned()).or_default().merge(*timing);
                }
                membership.push((i, id.to_owned()));
                return;
            }
            self.unresolved.push(i);
            return;
        };
        let call = self.calls.entry(target.call.into()).or_default();
        if let Some(id) = turn {
            if call.turn.as_deref().is_some_and(|v| v != id) {
                self.unresolved.push(i);
                return;
            }
            call.turn = Some(id.to_owned());
            if let ObservationKind::Turn { timing } = observation
                && !mirrored_span
            {
                self.turns.entry(id.to_owned()).or_default().merge(*timing);
            }
        }
        let facts = if let Some(block) = target.block {
            self.actions
                .entry(target.call.into())
                .or_default()
                .entry(block)
                .or_default()
        } else {
            call
        };
        facts.observe(obs, mirrored_span);
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn resolve(
        graph: &MessageGraph,
        calls: &[ObservedCall<'_>],
        external_metrics: &BTreeMap<String, CallMetrics>,
    ) -> Self {
        let mut out = Self {
            metrics: external_metrics.clone(),
            ..Self::default()
        };
        let links = bind(calls, graph, &mut out);
        if graph.events().is_empty() {
            return out;
        }
        let mut ordered: Vec<_> = graph.events().iter().enumerate().collect();
        ordered.sort_unstable_by_key(|(_, e)| (e.is_interval(), e.timestamp_ns, &e.id));
        let mut observations = Vec::with_capacity(graph.events().len());
        let mut span_attrs: HashMap<(Span, &str), &BTreeMap<String, Value>> = HashMap::new();
        for (i, e) in ordered {
            if let Some(Annotation { target, fact }) = &e.annotation {
                if out.direct(i, target, fact, &links).is_none() {
                    out.unresolved.push(i);
                }
                continue;
            }
            if e.is_interval()
                && let Some(id) = span(e)
                && let Some(name_str) = e.name.as_deref().filter(|n| !n.is_empty())
            {
                span_attrs.insert((id, name_str), &e.attributes);
            }
            observations.push(interpret_event(i, e));
        }

        let mut turns = HashMap::new();
        let mut parents = HashMap::new();
        for obs in &observations {
            if let Some(id) = span(obs.event) {
                if let Some(parent) = obs.event.trace.and_then(|t| t.parent_span_id) {
                    record_unique(&mut parents, id, (id.0, parent));
                }
                if let Some(turn) = obs.links.turn_id.as_deref() {
                    record_unique(&mut turns, id, turn);
                }
            }
        }
        for obs in &observations {
            if matches!(obs.observation, ObservationKind::Turn { .. })
                && let Some(id) = span(obs.event)
            {
                turns.entry(id).or_insert(Some(&obs.event.id));
            }
        }
        for &id in parents.keys() {
            inherit(&mut turns, &parents, id);
        }
        let mut membership = Vec::new();
        for obs in &observations {
            let mirrored_span = !obs.event.is_interval()
                && span(obs.event)
                    .zip(obs.event.name.as_deref().filter(|n| !n.is_empty()))
                    .and_then(|key| span_attrs.get(&key).copied())
                    .is_some_and(|s_attrs| attributes_compatible(&obs.event.attributes, s_attrs));
            out.apply_observation(obs, mirrored_span, &links, &turns, &mut membership);
        }
        if !membership.is_empty() {
            let known: HashSet<_> = out
                .calls
                .values()
                .filter_map(|f| f.turn.as_deref())
                .collect();
            for (i, id) in membership {
                if !known.contains(id.as_str()) {
                    out.unresolved.push(i);
                }
            }
        }
        for facts in out
            .calls
            .values_mut()
            .chain(out.actions.values_mut().flat_map(HashMap::values_mut))
        {
            deduplicate_matched_events(&mut facts.events, graph.events());
            facts.events.sort_unstable_by_key(|&i| {
                let event = &graph.events()[i];
                (event.timestamp_ns, &event.id)
            });
        }
        out.unresolved.sort_unstable();
        out
    }

    pub(crate) fn apply(&self, id: &str, steps: &mut [Step]) {
        let facts = self.calls.get(id);
        let metrics = self.metrics.get(id);
        if facts.is_none() && metrics.is_none() && self.actions.is_empty() {
            return;
        }
        for step in steps {
            if let Some(f) = facts {
                if let Some(turn) = &f.turn
                    && (step.source == StepSource::User || step.call_id.is_some())
                {
                    step.turn_id = Some(turn.clone());
                }
                if step.source == StepSource::Agent && step.call_id.is_some() {
                    step.extensions.merge_from(&f.extra);
                    step.start_time_ns = step.start_time_ns.or(f.timing.start_ns);
                    step.end_time_ns = step.end_time_ns.or(f.timing.end_ns);
                    if let Some(usage) = &f.usage {
                        let mut merged = usage.as_ref().clone();
                        if let Some(proxy) = &step.usage {
                            merged.apply_update(proxy);
                        }
                        step.usage = Some(merged);
                    }
                }
            }
            if let Some(m) = metrics
                && step.source == StepSource::Agent
                && step.call_id.is_some()
            {
                if let Some(start) = m.started_at_ns.filter(|&ns| ns != 0) {
                    step.start_time_ns = Some(start);
                }
                if let Some(end) = m.observed_at_ns.filter(|&ns| ns != 0) {
                    step.end_time_ns = Some(end);
                }
            }
            for action in &mut step.actions {
                if let Some(Locator::Reply {
                    call,
                    block: Some(block),
                }) = &action.call_locator
                    && let Some(f) = self.actions.get(call).and_then(|a| a.get(block))
                {
                    if let Some(approval) = f.approval.as_deref() {
                        action.approval = Some(approval.clone());
                    }
                    action.extensions.merge_from(&f.extra);
                    action.start_time_ns = action.start_time_ns.or(f.timing.start_ns);
                    action.end_time_ns = action.end_time_ns.or(f.timing.end_ns);
                    action.errored = action.errored.max(f.failed);
                }
            }
        }
    }

    pub(crate) fn turn_timing(&self, id: &str) -> Option<Timing> {
        self.turns.get(id).copied()
    }

    pub(crate) fn group(&self, steps: Vec<Step>) -> Vec<Turn> {
        let mut index = HashMap::new();
        let mut turns = Vec::new();
        for step in steps {
            if let Some(id) = step.turn_id.as_deref() {
                let pos = *index.entry(id.to_owned()).or_insert_with(|| {
                    turns.push(Turn {
                        id: id.to_owned(),
                        timing: self.turns.get(id).copied().unwrap_or_default(),
                        steps: Vec::new(),
                    });
                    turns.len() - 1
                });
                turns[pos].steps.push(step);
            }
        }
        turns
    }
}
