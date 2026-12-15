use std::{
    collections::{BTreeMap, HashMap, hash_map::Entry},
    sync::OnceLock,
};

use mpx_model::Message;

use crate::{
    CallKind, CallMetrics, Event, annotation::Annotations, classifier::classify_record,
    lineage::Resolved,
};

mod capture;
mod thread;
mod tips;

pub use capture::{CallPath, GraphParts, MessageNode};
pub use thread::{Delegation, Thread, ThreadCall};

/// A session's captured calls, shared message paths, and lazily resolved histories.
#[derive(Debug)]
pub struct MessageGraph {
    session: String,
    events: Vec<Event>,
    event_ids: HashMap<String, usize>,
    nodes: Vec<MessageNode>,
    node_index: BTreeMap<String, usize>,
    // Only the preceding submission needs a forward index during capture.
    recent_path: Vec<usize>,
    calls: Vec<CallPath>,
    call_index: HashMap<String, usize>,
    capture_order: OnceLock<Vec<usize>>,
    metrics: BTreeMap<String, CallMetrics>,
    annotations: OnceLock<Annotations>,
    resolved: OnceLock<ResolvedGraph>,
}

impl MessageGraph {
    /// Attach call-level gateway measurements without copying message content.
    #[must_use]
    pub fn with_call_metrics(mut self, metrics: BTreeMap<String, CallMetrics>) -> Self {
        self.metrics = metrics;
        self.annotations.take();
        self
    }

    /// Captured gateway measurements, keyed by call identity.
    ///
    /// Includes both store-supplied metrics attached via [`Self::with_call_metrics`]
    /// and direct [`crate::Fact::Metrics`] annotations in the graph.
    #[must_use]
    pub fn call_metrics(&self) -> &BTreeMap<String, CallMetrics> {
        if self.events.is_empty() {
            return &self.metrics;
        }
        &self.annotations().metrics
    }

    /// Events matched to the call itself, ordered by timestamp and ID.
    /// Use [`Self::events`] for the full capture, including duplicates and unmatched events.
    pub fn events_for_call(&self, call: &str) -> impl ExactSizeIterator<Item = &Event> {
        self.matched_events(call, None)
    }

    /// Events matched to a zero-based reply block, ordered by timestamp and ID.
    pub fn events_for_reply_block(
        &self,
        call: &str,
        block: usize,
    ) -> impl ExactSizeIterator<Item = &Event> {
        self.matched_events(call, Some(block))
    }

    fn matched_events(
        &self,
        call: &str,
        reply_block: Option<usize>,
    ) -> impl ExactSizeIterator<Item = &Event> {
        self.annotations()
            .events_for(call, reply_block)
            .iter()
            .map(|&i| &self.events[i])
    }

    /// Open a thread at the selected call, including nonterminal calls.
    ///
    /// A captured call has a view even when its thread identity is unknown.
    #[must_use]
    pub fn thread(&self, call_id: &str) -> Option<Thread<'_>> {
        let graph = self.resolved();
        graph
            .lineage
            .index(call_id)
            .map(|index| Thread::new(self, index))
    }

    /// Terminal conversation histories in descending capture order. Auxiliary calls, interrupted
    /// calls, and failures whose history another tip already covers are omitted.
    pub fn tips(&self) -> impl ExactSizeIterator<Item = Thread<'_>> + '_ {
        self.tips_with_policy(crate::TipPolicy::Conversation)
    }

    /// Terminal histories under the selected interruption policy, newest first.
    pub fn tips_with_policy(
        &self,
        policy: crate::TipPolicy,
    ) -> impl ExactSizeIterator<Item = Thread<'_>> + '_ {
        Thread::from_indices(self, self.resolved().lineage.tip_indices(policy))
    }

    /// Open the identified main thread at its latest tip.
    ///
    /// Returns `None` if the available evidence does not identify a main thread.
    #[must_use]
    pub fn main(&self) -> Option<Thread<'_>> {
        let graph = self.resolved();
        graph
            .lineage
            .thread_graph()
            .main()
            .and_then(|id| graph.lineage.identified_tips(id).first())
            .map(|&index| Thread::new(self, index))
    }

    /// Open the main thread, falling back to the newest visible tip when
    /// the capture does not identify a main thread.
    #[must_use]
    pub fn main_or_latest(&self) -> Option<Thread<'_>> {
        self.main().or_else(|| self.tips().next())
    }

    /// Observations that could not be safely attached.
    pub fn unresolved_events(&self) -> impl ExactSizeIterator<Item = &Event> {
        self.annotations()
            .unresolved
            .iter()
            .map(|&i| &self.events()[i])
    }

    /// Counts of linked and unmatched runtime records.
    #[must_use]
    pub fn annotation_stats(&self) -> crate::AnnotationStats {
        let unresolved = self.annotations().unresolved.len();
        crate::AnnotationStats {
            matched: self.events().len() - unresolved,
            unresolved,
        }
    }

    fn resolved(&self) -> &ResolvedGraph {
        self.resolved.get_or_init(|| self.build_graph())
    }

    fn annotations(&self) -> &Annotations {
        self.annotations
            .get_or_init(|| Annotations::resolve(self, &self.metrics))
    }

    // Paths can arrive in any order. Memoize the first message of each
    // prefix so classifying a growing history only walks each edge once.
    pub(crate) fn classified_calls(
        &self,
    ) -> impl ExactSizeIterator<Item = (&CallPath, Option<&str>, CallKind)> {
        let mut roots = HashMap::new();
        let mut pending = Vec::new();
        self.calls.iter().map(move |path| {
            let record = &path.envelope;
            if record.agent.is_some() {
                return (path, record.agent.as_deref(), record.kind);
            }
            let mut last = path.tip.as_deref().and_then(|id| self.node(id));
            let mut instruction = None;
            while let Some(node) = last.filter(|node| node.message.is_request_instruction()) {
                instruction = Some(&node.message);
                last = node.parent.as_deref().and_then(|id| self.node(id));
            }
            let first = instruction.or_else(|| {
                let mut node = last?;
                let root = loop {
                    if let Some(&first) = roots.get(node.id.as_str()) {
                        break first;
                    }
                    pending.push(node.id.as_str());
                    let Some(parent) = node.parent.as_deref() else {
                        break &node.message;
                    };
                    node = self.node(parent).expect("validated parent");
                };
                while let Some(id) = pending.pop() {
                    roots.insert(id, root);
                }
                Some(root)
            });
            let (agent, inferred) = classify_record(record, first, last.map(|node| &node.message));
            let kind = if record.kind == CallKind::Turn && record.thread.is_none() {
                inferred.unwrap_or(record.kind)
            } else {
                record.kind
            };
            (path, agent, kind)
        })
    }

    fn build_graph(&self) -> ResolvedGraph {
        let mut observations: Vec<_> = self
            .classified_calls()
            .enumerate()
            .map(|(index, (path, agent, kind))| path.observe(index, agent, kind))
            .collect();
        let nodes = self
            .node_index
            .iter()
            .map(|(id, &idx)| (id.as_str(), self.nodes[idx].observe()))
            .collect();
        let lineage = crate::resolver::resolve(self.session(), &observations, &nodes)
            .expect("validated graph resolves without error");
        ResolvedGraph::build(lineage, self, &mut observations)
    }
}

impl Clone for MessageGraph {
    fn clone(&self) -> Self {
        Self {
            session: self.session.clone(),
            events: self.events.clone(),
            event_ids: self.event_ids.clone(),
            nodes: self.nodes.clone(),
            node_index: self.node_index.clone(),
            recent_path: self.recent_path.clone(),
            calls: self.calls.clone(),
            call_index: self.call_index.clone(),
            capture_order: OnceLock::new(),
            metrics: self.metrics.clone(),
            annotations: OnceLock::new(),
            resolved: OnceLock::new(),
        }
    }
}

#[derive(Debug)]
struct ResolvedGraph {
    lineage: Resolved,
    outputs: Vec<Option<usize>>,
    messages: Vec<Node>,
}

#[derive(Debug)]
struct Node {
    parent: Option<usize>,
    message: GraphMessage,
}

#[derive(Debug)]
enum GraphMessage {
    Submitted(usize),
    Reply(Message),
}

impl ResolvedGraph {
    fn build(
        mut lineage: Resolved,
        graph: &MessageGraph,
        observations: &mut [crate::ObservedCall<'_>],
    ) -> Self {
        let mut outputs = Vec::with_capacity(graph.calls.len());
        let mut messages = Vec::new();
        let mut inputs = HashMap::new();
        let mut edges = HashMap::new();
        let mut digests = HashMap::new();
        let mut pending = Vec::new();
        for entry in lineage.entries() {
            let call = &graph.calls[entry.call_index];
            let continuation = entry.parent.filter(|_| !entry.resets_context());
            let from = entry.submitted_from;
            let mut parent = continuation.and_then(|index| outputs[index]);
            let mut append = |parent, node_idx: usize| {
                let digest = match digests.entry(node_idx) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        *entry.insert(message_digest(&graph.nodes[node_idx].message))
                    }
                };
                *edges.entry((parent, digest)).or_insert_with(|| {
                    let index = messages.len();
                    messages.push(Node {
                        parent,
                        message: GraphMessage::Submitted(node_idx),
                    });
                    index
                })
            };
            // The same submitted node can be attached to different response histories.
            let anchor = (parent, from);
            let mut path = call.tip.as_deref();
            for _ in from..call.length {
                let id = path.expect("validated graph submitted suffix");
                let node_idx = graph.node_index[id];
                if let Some(&index) = inputs.get(&(anchor, node_idx)) {
                    parent = Some(index);
                    break;
                }
                let node = &graph.nodes[node_idx];
                if !node.message.is_request_instruction() {
                    pending.push(node_idx);
                }
                path = node.parent.as_deref();
            }
            while let Some(node_idx) = pending.pop() {
                let index = append(parent, node_idx);
                inputs.insert((anchor, node_idx), index);
                parent = Some(index);
            }
            for (_, id) in &entry.request_instructions {
                parent = Some(append(parent, graph.node_index[id]));
            }
            let input = parent;
            // Reuse the message materialized for replay matching. Interrupted
            // calls can contribute partial output but cannot prove a replay.
            let observed = &mut observations[entry.call_index];
            let reply = if observed.interrupted {
                call.envelope
                    .outcome
                    .observed_response()
                    .map(mpx_model::ModelResponse::to_message)
            } else {
                observed.reply.take().map(std::borrow::Cow::into_owned)
            };
            let reply = reply.map(|message| {
                let index = messages.len();
                messages.push(Node {
                    parent: input,
                    message: GraphMessage::Reply(message),
                });
                index
            });
            outputs.push(reply.or(input));
        }
        tips::prune_failures(&mut lineage, graph, &outputs, &messages, &digests);
        Self {
            lineage,
            outputs,
            messages,
        }
    }
}

fn message_digest(message: &Message) -> [u8; 32] {
    let mut normalized = message.clone();
    normalized
        .content
        .retain(|block| !block.is_empty_responses_reasoning_text());
    let mut value =
        serde_json::to_value(normalized).expect("validated graph message is JSON-serializable");
    value.sort_all_objects();
    mpx_model::json::digest_counted(&value)
        .expect("validated graph message is JSON-serializable")
        .0
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mpx_model::{ApiError, ApiErrorKind, Block, ModelRequest, ModelResponse, Protocol, Role};

    use super::*;
    use crate::{
        CallOutcome, CallRecord, Locator, Result, ThreadMetadata, ThreadRole, classify_call,
    };
    use serde_json::{Value, json};

    fn call(id: &str, sequence: u64, messages: Vec<Message>, outcome: CallOutcome) -> CallRecord {
        CallRecord::builder()
            .id(id)
            .sequence(sequence)
            .request(
                ModelRequest::builder()
                    .model("model")
                    .messages(messages)
                    .build(),
            )
            .outcome(outcome)
            .build()
    }

    fn reply(id: &str, text: &str) -> ModelResponse {
        ModelResponse::builder()
            .id(id)
            .model("model")
            .content(vec![Block::text(text)])
            .build()
    }

    #[test]
    fn annotations_and_lineage_refresh_independently() -> Result<()> {
        let mut graph = MessageGraph::new("session");
        graph.push_call(CallRecord::new(
            "first",
            1,
            ModelRequest::default(),
            ModelResponse::text("reply"),
        ))?;
        let event = Event::annotation(
            "turn",
            1,
            Locator::Call {
                call: "first".into(),
            },
            crate::Fact::TurnMembership("one".into()),
        )?;
        graph.push_event(event)?;
        assert_eq!(graph.annotation_stats().matched, 1);
        assert!(graph.resolved.get().is_none());
        assert_eq!(graph.tips().len(), 1);
        let mut graph = graph.with_call_metrics(BTreeMap::new());
        assert!(graph.annotations.get().is_none());
        assert!(graph.resolved.get().is_some());
        graph.push_event(Event::builder().id("other").timestamp_ns(2).build())?;
        assert!(graph.resolved.get().is_some());
        assert_eq!(graph.annotation_stats().unresolved, 1);
        graph.push_call(CallRecord::new(
            "next",
            2,
            ModelRequest::default(),
            ModelResponse::text("new"),
        ))?;
        assert!(graph.resolved.get().is_none());
        assert!(graph.annotations.get().is_none());
        Ok(())
    }

    #[test]
    fn all_nodes_are_reachable_and_unverified_replays_keep_their_own_path() -> Result<()> {
        let input = Message::text(Role::User, "question");
        let answer = Message::text(Role::Assistant, "reply");
        let suffix = Message::text(Role::User, "follow-up");
        let a = call(
            "a",
            1,
            vec![input.clone()],
            CallOutcome::complete(reply("answer", "reply")),
        );
        let b = call(
            "b",
            1,
            vec![input.clone()],
            CallOutcome::complete(reply("different", "reply")),
        );
        let ambiguous = call(
            "ambiguous",
            2,
            vec![input.clone(), answer.clone(), suffix.clone()],
            CallOutcome::Interrupted {
                partial: Some(reply("partial", "partial")),
                error: None,
            },
        );
        let mut continued = call(
            "continued",
            1,
            vec![suffix.clone()],
            CallOutcome::Error {
                error: ApiError::new(ApiErrorKind::BadResponse, "failed"),
            },
        );
        continued.request.previous_response_id = Some("answer".into());
        let mut other_continuation = continued.clone();
        other_continuation.id = "continued-b".into();
        other_continuation.request.previous_response_id = Some("different".into());
        let mut auxiliary = continued.clone();
        auxiliary.id = "aux".into();
        auxiliary.kind = CallKind::Auxiliary;
        let records = [ambiguous, continued, other_continuation, auxiliary, b, a];
        let graph = MessageGraph::from_calls("session", records.clone())?;
        let resolved = graph.resolved();
        let output = |id| resolved.outputs[resolved.lineage.index(id).unwrap()].unwrap();
        let parent = |index: usize| resolved.messages[index].parent;
        let a = output("a");
        let b = output("b");
        let ambiguous_input = parent(output("ambiguous")).unwrap();

        assert_eq!(parent(a), parent(b));
        assert_ne!(a, b);
        assert_eq!(parent(output("continued")), Some(a));
        assert_eq!(parent(output("continued-b")), Some(b));
        assert_ne!(parent(ambiguous_input), Some(a));
        assert_ne!(parent(ambiguous_input), Some(b));
        assert_eq!(
            graph.thread("continued").unwrap().messages(),
            [&input, &answer, &suffix]
        );
        let aux = graph.thread("aux").unwrap();
        assert_eq!(aux.messages(), [&suffix]);
        assert_eq!(aux.tips().len(), 0);
        assert_eq!(
            graph.thread("ambiguous").unwrap().messages().last(),
            Some(&&Message::text(Role::Assistant, "partial"))
        );
        assert!(graph.thread("missing").is_none());
        assert!(!graph.tips().any(|thread| thread.tip_id() == "aux"));
        assert!(graph.main().is_none());
        for record in records {
            assert_eq!(graph.call(&record.id), Some(record));
        }

        // These failures have equal messages but belong to distinct unidentified roots.
        assert_eq!(
            graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
            ["continued-b", "continued"]
        );

        let mut visited = std::collections::HashSet::new();
        for &output in &resolved.outputs {
            let mut parent = output;
            while let Some(index) = parent {
                if !visited.insert(index) {
                    break;
                }
                parent = resolved.messages[index].parent;
                assert!(parent.is_none_or(|parent| parent < index));
            }
        }
        assert_eq!(visited.len(), resolved.messages.len());
        Ok(())
    }

    fn failed_call(id: &str, sequence: u64, messages: Vec<Message>) -> CallRecord {
        call(
            id,
            sequence,
            messages,
            CallOutcome::Error {
                error: ApiError::new(ApiErrorKind::BadResponse, "failed"),
            },
        )
    }

    #[test]
    fn failed_tips_are_filtered_only_within_the_same_history_group() -> Result<()> {
        let prompt = Message::text(Role::User, "hello");
        let unique = Message::text(Role::User, "different input");
        let mut records = [
            failed_call("failed", 1, vec![prompt.clone()]),
            call(
                "retry",
                2,
                vec![prompt.clone()],
                CallOutcome::complete(reply("one", "answer")),
            ),
            call(
                "alternate",
                3,
                vec![prompt.clone()],
                CallOutcome::complete(reply("two", "answer")),
            ),
            failed_call("distinct", 4, vec![prompt.clone(), unique]),
            failed_call("late-error", 5, vec![prompt.clone()]),
            failed_call("worker", 6, vec![prompt.clone()]),
            failed_call("anonymous", 7, vec![prompt]),
        ];
        for record in &mut records[..5] {
            record.thread = Some(ThreadMetadata {
                role: ThreadRole::User {
                    matches_session: true,
                },
                ..ThreadMetadata::new("codex:session")
            });
        }
        records[5].thread = Some(ThreadMetadata::new("codex:worker"));
        let graph = MessageGraph::from_calls("session", records)?;
        assert_eq!(
            graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
            ["anonymous", "worker", "distinct", "alternate", "retry"]
        );
        assert_eq!(graph.main().unwrap().tip_id(), "distinct");
        for id in ["failed", "late-error"] {
            assert_eq!(
                graph
                    .thread(id)
                    .unwrap()
                    .tips()
                    .map(Thread::tip_id)
                    .collect::<Vec<_>>(),
                ["distinct", "alternate", "retry"]
            );
            assert!(matches!(
                graph.call(id).unwrap().outcome,
                CallOutcome::Error { .. }
            ));
        }
        Ok(())
    }

    #[test]
    fn equal_history_with_distinct_reply_nodes_covers_a_failed_tip() -> Result<()> {
        let prompt = Message::text(Role::User, "question");
        let follow = Message::text(Role::User, "follow-up");
        let mut first = call(
            "first",
            1,
            vec![prompt.clone()],
            CallOutcome::complete(reply("a", "same")),
        );
        let mut second = call(
            "second",
            2,
            vec![prompt],
            CallOutcome::complete(reply("b", "same")),
        );
        let mut failed = failed_call("failed", 3, vec![follow.clone()]);
        let mut success = call(
            "success",
            4,
            vec![follow],
            CallOutcome::complete(reply("done", "ok")),
        );
        for (record, parent) in [(&mut failed, "a"), (&mut success, "b")] {
            record.request.previous_response_id = Some(parent.into());
        }
        for record in [&mut first, &mut second, &mut failed, &mut success] {
            record.thread = Some(ThreadMetadata::new("thread"));
        }
        let graph = MessageGraph::from_calls("session", [first, second, failed, success])?;
        assert_eq!(
            graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
            ["success"]
        );
        assert_eq!(graph.thread("failed").unwrap().root().id(), "first");
        assert_eq!(graph.thread("success").unwrap().root().id(), "second");
        Ok(())
    }

    #[test]
    fn empty_responses_reasoning_text_does_not_keep_a_failed_tip() -> Result<()> {
        let prompt = Message::text(Role::User, "question");
        let follow = Message::text(Role::User, "follow-up");
        let mut captured = reply("a", "same");
        captured.content.insert(
            0,
            Block::native(
                Protocol::Responses,
                json!({"type":"reasoning_text","text":""}),
                vec![],
            ),
        );
        let mut first = call(
            "first",
            1,
            vec![prompt.clone()],
            CallOutcome::complete(captured),
        );
        let mut second = call(
            "second",
            2,
            vec![prompt],
            CallOutcome::complete(reply("b", "same")),
        );
        let mut failed = failed_call("failed", 3, vec![follow.clone()]);
        let mut success = call(
            "success",
            4,
            vec![follow],
            CallOutcome::complete(reply("done", "ok")),
        );
        for (record, parent) in [(&mut failed, "a"), (&mut success, "b")] {
            record.request.previous_response_id = Some(parent.into());
        }
        for record in [&mut first, &mut second, &mut failed, &mut success] {
            record.thread = Some(ThreadMetadata::new("thread"));
        }
        let graph = MessageGraph::from_calls("session", [first, second, failed, success])?;
        assert_eq!(
            graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
            ["success"]
        );
        Ok(())
    }

    #[test]
    fn failed_only_thread_retains_latest_maximal_history() -> Result<()> {
        let short = vec![Message::text(Role::User, "question")];
        let mut long = short.clone();
        long.push(Message::text(Role::User, "follow-up"));
        let mut records = [
            failed_call("older", 1, long.clone()),
            failed_call("newer", 2, long),
            failed_call("prefix", 3, short),
            failed_call("empty", 4, vec![]),
        ];
        for record in &mut records {
            record.thread = Some(ThreadMetadata::new("thread"));
        }
        let graph = MessageGraph::from_calls("session", records)?;
        assert_eq!(
            graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
            ["newer"]
        );
        Ok(())
    }

    #[test]
    fn compaction_preserves_provenance_without_retaining_discarded_messages() -> Result<()> {
        let old = Message::text(Role::User, "old history");
        let replacement =
            Message::text(Role::User, "<CONTEXT_SUMMARY>replacement</CONTEXT_SUMMARY>");
        let unmatched = Message::text(Role::User, "<CONTEXT_SUMMARY>unmatched</CONTEXT_SUMMARY>");
        let source = call(
            "source",
            1,
            vec![
                old,
                Message::text(
                    Role::User,
                    concat!(
                        "You have been working on the task described above but have not yet completed it.",
                        " Wrap your response in <summary></summary> tags."
                    ),
                ),
            ],
            CallOutcome::complete(reply("summary", "<summary>replacement</summary>")),
        );
        let linked = call(
            "linked",
            2,
            vec![replacement.clone()],
            CallOutcome::interrupted(None),
        );
        let detached = call(
            "detached",
            3,
            vec![unmatched.clone()],
            CallOutcome::interrupted(None),
        );
        let graph = MessageGraph::from_calls("session", [source, linked, detached])?;
        let linked = graph.thread("linked").unwrap();
        assert_eq!(linked.messages(), [&replacement]);
        let calls = linked.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id(), "source");
        assert_eq!(
            calls[1].compaction().unwrap().source,
            Some(Locator::Reply {
                call: "source".to_owned(),
                block: Some(0),
            })
        );
        let detached = graph.thread("detached").unwrap();
        assert_eq!(detached.messages(), [&unmatched]);
        assert!(detached.delegation().is_none());
        let root = detached.root();
        assert_eq!(root.id(), "detached");
        assert!(root.compaction().unwrap().source.is_none());
        Ok(())
    }

    #[test]
    fn delegation_exposes_all_parent_tips() -> Result<()> {
        let mut parent = call(
            "parent",
            1,
            vec![],
            CallOutcome::complete(reply("launch", "start worker")),
        );
        parent.thread = Some(ThreadMetadata {
            role: ThreadRole::User {
                matches_session: true,
            },
            ..ThreadMetadata::new("codex:session")
        });
        let mut child = call(
            "child",
            2,
            vec![],
            CallOutcome::complete(reply("worker-reply", "worker result")),
        );
        child.thread = Some(ThreadMetadata {
            role: ThreadRole::Delegated {
                parent: "codex:session".to_owned(),
            },
            labels: BTreeMap::from([
                ("kind".to_owned(), "thread_spawn".to_owned()),
                ("name".to_owned(), "Worker".to_owned()),
            ]),
            ..ThreadMetadata::new("codex:worker")
        });
        let follow_up = |id, sequence, response_id: &str| {
            let mut tail = call(id, sequence, vec![], CallOutcome::complete(reply(id, id)));
            tail.request.previous_response_id = Some(response_id.into());
            tail
        };
        let graph = MessageGraph::from_calls(
            "session",
            [
                parent,
                child,
                follow_up("parent-left", 3, "launch"),
                follow_up("parent-right", 4, "launch"),
                follow_up("worker-later", 5, "worker-reply"),
            ],
        )?;
        let worker = graph.thread("child").unwrap();
        assert_eq!(worker.label(), Some("Worker"));
        assert_eq!(worker.labels()["kind"], "thread_spawn");
        let Delegation {
            parent: delegate,
            launches,
        } = worker.delegation().unwrap();
        let parent = graph.thread("parent").unwrap();
        assert_eq!(delegate.id(), parent.id());
        assert_eq!(delegate.tip_id(), "parent-right");
        assert_eq!(launches, []);
        assert_eq!(
            graph.tips().next().map(Thread::tip_id),
            Some("worker-later")
        );
        let worker_later = graph.thread("worker-later").unwrap();
        assert_eq!(
            worker_later
                .calls()
                .iter()
                .map(|call| call.id())
                .collect::<Vec<_>>(),
            ["child", "worker-later"]
        );
        let main = graph.main().unwrap();
        assert_eq!(main.tip_id(), "parent-right");
        assert_eq!(graph.main_or_latest().unwrap().tip_id(), main.tip_id());
        assert!(main.is_main());
        assert!(!worker.is_main());
        assert_eq!(
            main.calls()
                .iter()
                .map(|call| call.id())
                .collect::<Vec<_>>(),
            ["parent", "parent-right"]
        );
        assert_eq!(
            delegate.tips().map(Thread::tip_id).collect::<Vec<_>>(),
            ["parent-right", "parent-left"]
        );
        assert_eq!(
            parent.tips().map(Thread::tip_id).collect::<Vec<_>>(),
            ["parent-right", "parent-left"]
        );
        Ok(())
    }

    #[test]
    fn forked_worker_history_starts_at_child_boundary() -> Result<()> {
        let base = Message::text(Role::System, "base");
        let request = Message::text(Role::User, "parent request");
        let answer = Message::text(Role::Assistant, "parent answer");
        let inherited = Message::text(Role::User, "parent follow-up");
        let marker = Message::text(
            Role::System,
            "You are now a newly spawned child agent. The preceding conversation is inherited parent context.",
        );
        let task = Message::text(Role::User, "child task");
        let mut spawn = call(
            "spawn",
            1,
            vec![base.clone(), request.clone()],
            CallOutcome::complete(reply("parent", "parent answer")),
        );
        spawn.thread = Some(ThreadMetadata {
            role: ThreadRole::User {
                matches_session: true,
            },
            ..ThreadMetadata::new("codex:main")
        });
        let mut main_tail = call(
            "main-tail",
            2,
            vec![
                base.clone(),
                request.clone(),
                answer.clone(),
                inherited.clone(),
            ],
            CallOutcome::complete(reply("main-tail", "main tail answer")),
        );
        main_tail.thread = Some(ThreadMetadata {
            role: ThreadRole::User {
                matches_session: true,
            },
            ..ThreadMetadata::new("codex:main")
        });
        let mut worker = call(
            "worker",
            3,
            vec![
                base,
                request,
                answer,
                inherited,
                marker.clone(),
                task.clone(),
            ],
            CallOutcome::complete(reply("worker", "worker answer")),
        );
        worker.thread = Some(ThreadMetadata {
            role: ThreadRole::Delegated {
                parent: "codex:main".to_owned(),
            },
            ..ThreadMetadata::new("codex:worker")
        });

        let graph = MessageGraph::from_calls("session", [spawn, main_tail, worker])?;
        let worker = graph.thread("worker").unwrap();

        assert_eq!(worker.root().submitted_from(), 4);
        assert_eq!(
            worker.messages(),
            [
                &marker,
                &task,
                &Message::text(Role::Assistant, "worker answer")
            ]
        );
        Ok(())
    }

    fn launch_messages(id: &str, name: &str, arguments: &Value, is_error: bool) -> [Message; 2] {
        [
            Message::builder()
                .role(Role::Assistant)
                .content(vec![Block::tool_call(id, name, arguments.to_string())])
                .build(),
            Message::builder()
                .role(Role::Tool)
                .content(vec![Block::ToolResult(mpx_model::ToolResultBlock {
                    call_id: id.into(),
                    name: Some(name.into()),
                    output: mpx_model::ToolOutput::text("result"),
                    status: Some(is_error).into(),
                    extensions: mpx_model::Extensions::new(),
                })])
                .build(),
        ]
    }

    #[test]
    fn unidentified_client_pairs_delegation_results_with_calls_on_the_same_path() -> Result<()> {
        let mut graph = MessageGraph::new("conversation");
        let root = Message::text(Role::User, "main prompt");
        let capture = |id, sequence, messages| {
            let user_agent = "unrecognized-client/1.0";
            let mut record = call(
                id,
                sequence,
                messages,
                CallOutcome::complete(reply(id, "reply")),
            );
            assert_eq!(
                classify_call("session", &[("user-agent", user_agent)], Some(&mut record)),
                None
            );
            assert!(record.thread.is_none());
            assert!(record.agent.is_none());
            record.user_agent = Some(user_agent.into());
            record
        };
        for (id, name, prompt, is_error) in [
            ("failed", "Agent", "failed worker", true),
            ("unrelated", "lookup", "unrelated tool", false),
            ("successful", "Agent", "successful worker", false),
        ] {
            let messages = std::iter::once(root.clone())
                .chain(launch_messages(
                    "shared",
                    name,
                    &json!({"prompt": prompt}),
                    is_error,
                ))
                .collect();
            graph.push_call(capture(id, 1, messages))?;
        }
        for id in ["failed worker", "successful worker"] {
            graph.push_call(capture(id, 2, vec![Message::text(Role::User, id)]))?;
        }
        assert_eq!(graph.thread("failed worker").and_then(Thread::id), None);
        let worker = graph
            .thread("successful worker")
            .expect("successful launch identifies the worker");
        let parent = graph
            .thread("successful")
            .expect("successful launch identifies the parent");
        let link = worker.delegation().expect("worker has a resolved parent");
        assert_eq!(link.parent.id(), parent.id());
        assert_eq!(link.parent.tip_id(), "successful");
        Ok(())
    }

    #[test]
    fn a_late_tool_result_can_confirm_an_earlier_launch_but_a_late_launch_cannot() -> Result<()> {
        let root = Message::text(Role::User, "parent request");
        let [tool, result] =
            launch_messages("spawn", "Agent", &json!({"prompt": "worker prompt"}), false);
        for earlier_reply in [true, false] {
            let parent_response = if earlier_reply {
                Some(CallOutcome::complete(
                    ModelResponse::builder()
                        .id("parent")
                        .model("model")
                        .content(tool.content.clone())
                        .build(),
                ))
            } else {
                None
            };
            let graph = MessageGraph::from_calls(
                "conversation",
                [
                    call(
                        "parent",
                        1,
                        vec![root.clone()],
                        parent_response.unwrap_or_else(|| {
                            CallOutcome::complete(reply("parent", "before launch"))
                        }),
                    ),
                    call(
                        "worker",
                        2,
                        vec![Message::text(Role::User, "worker prompt")],
                        CallOutcome::complete(reply("worker", "done")),
                    ),
                    call(
                        "parent-result",
                        3,
                        vec![root.clone(), tool.clone(), result.clone()],
                        CallOutcome::complete(reply("parent-result", "done")),
                    ),
                ],
            )?;
            assert_eq!(
                graph
                    .thread("worker")
                    .and_then(Thread::delegation)
                    .is_some(),
                earlier_reply
            );
        }
        Ok(())
    }

    #[test]
    fn antigravity_search_workers_match_the_query_between_launch_and_result() -> Result<()> {
        let mut history = vec![Message::text(Role::User, "Research PDF limits")];
        let search = json!({"query": "PDF tokens", "domain": "ai.google.dev"});
        let system = Message::text(
            Role::System,
            "You are a search engine bot. You MUST perform a web search.",
        );
        let query = Message::text(Role::User, "PDF tokens site:ai.google.dev");
        let answer = |id, sequence, messages| {
            call(
                id,
                sequence,
                messages,
                CallOutcome::complete(reply(id, "answer")),
            )
        };
        let worker = |id, sequence| answer(id, sequence, vec![system.clone(), query.clone()]);
        let mut graph = MessageGraph::new("session");
        for (id, worker_id, sequence) in [("search-1", "worker-1", 1), ("search-2", "worker-2", 4)]
        {
            let [tool, result] = launch_messages(id, "search_web", &search, false);
            let mut response = reply(id, "");
            response.content.clone_from(&tool.content);
            graph.push_call(call(
                id,
                sequence,
                history.clone(),
                CallOutcome::complete(response),
            ))?;
            graph.push_call(worker(worker_id, sequence + 1))?;
            history.extend([tool, result]);
        }
        graph.push_call(answer("finished", 6, history))?;
        graph.push_call(answer("ordinary-query", 3, vec![query.clone()]))?;
        graph.push_call(worker("late-worker", 7))?;

        let assert_links = |graph: &MessageGraph, expected: &[(&str, Option<&str>)]| {
            for &(id, parent) in expected {
                let link = graph.thread(id).expect("recorded call").delegation();
                assert_eq!(
                    link.as_ref().map(|link| link.parent.tip_id()),
                    parent,
                    "{id}"
                );
                if let Some(link) = link {
                    assert_eq!(
                        link.launches,
                        [Locator::Reply {
                            call: link.parent.tip_id().into(),
                            block: Some(0),
                        }]
                    );
                }
            }
        };
        assert_links(
            &graph,
            &[
                ("worker-1", Some("search-1")),
                ("worker-2", Some("search-2")),
                ("ordinary-query", None),
                ("late-worker", None),
            ],
        );

        graph.push_call(worker("duplicate", 3))?;
        assert_links(
            &graph,
            &[
                ("worker-1", None),
                ("duplicate", None),
                ("worker-2", Some("search-2")),
            ],
        );
        Ok(())
    }
}
