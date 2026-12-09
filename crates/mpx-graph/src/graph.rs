use std::collections::{BTreeMap, HashMap, hash_map::Entry};

use mpx_protocol::Message;
use once_cell::sync::OnceCell;

use crate::{
    CallKind, CallOutcome, Error, Result,
    classifier::classify_record,
    lineage::Resolved,
    snapshot::{CallPath, MessageNode, Snapshot},
};

mod thread;

pub use thread::{Thread, ThreadLink};

/// Resolved message and call relationships for a captured session.
#[derive(Debug)]
pub struct MessageGraph {
    snapshot: Snapshot,
    resolved: OnceCell<Graph>,
}

impl MessageGraph {
    /// Build a graph over a validated compact capture using automatic classification.
    /// Use [`Snapshot::from_calls`] to compact full call records first.
    #[must_use]
    pub const fn from_snapshot(snapshot: Snapshot) -> Self {
        Self {
            snapshot,
            resolved: OnceCell::new(),
        }
    }

    /// Borrow the compact capture, including exact submitted message paths.
    #[must_use]
    pub const fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }

    /// Open a thread at the selected call, including nonterminal calls.
    ///
    /// A captured call has a view even when its thread identity is unknown.
    ///
    /// # Errors
    /// Returns an error if the graph cannot be built.
    pub fn thread(&self, call_id: &str) -> Result<Option<Thread<'_>>> {
        let graph = self.graph()?;
        Ok(graph
            .lineage
            .index(call_id)
            .map(|index| Thread::new(&self.snapshot, graph, index)))
    }

    /// Threads at every terminal call in descending capture order, excluding auxiliary and
    /// interrupted calls.
    ///
    /// # Errors
    /// Returns an error if the graph cannot be built.
    pub fn tips(&self) -> Result<impl ExactSizeIterator<Item = Thread<'_>> + '_> {
        let graph = self.graph()?;
        Ok(Thread::from_indices(
            &self.snapshot,
            graph,
            graph.lineage.tip_indices(),
        ))
    }

    /// Open the identified main thread at its latest tip.
    ///
    /// Returns `None` if the available evidence does not identify a main thread.
    ///
    /// # Errors
    /// Returns an error if the graph cannot be built.
    pub fn main(&self) -> Result<Option<Thread<'_>>> {
        let graph = self.graph()?;
        Ok(graph
            .lineage
            .thread_graph()
            .main()
            .and_then(|id| graph.lineage.identified_tips(id).first())
            .map(|&index| Thread::new(&self.snapshot, graph, index)))
    }

    fn graph(&self) -> Result<&Graph> {
        self.resolved.get_or_try_init(|| self.build_graph())
    }

    fn build_graph(&self) -> Result<Graph> {
        let session = self.snapshot.session();
        let observations: Vec<_> = self
            .snapshot
            .calls()
            .map(|path| {
                let last_message = path
                    .tip
                    .as_deref()
                    .map(|id| &self.snapshot.nodes[id].message);
                let facts = classify_record(session, &path.envelope, last_message);
                let mut call = path.observe();
                if call.kind == CallKind::Turn
                    && call.agent.is_none()
                    && call.thread.is_none()
                    && let Some(kind) = facts.kind
                {
                    call.kind = kind;
                }
                call.agent = call.agent.or(facts.agent);
                call.thread = call.thread.or(facts.thread);
                call
            })
            .collect();
        let nodes = self
            .snapshot
            .nodes
            .iter()
            .map(|(id, node)| (id.as_str(), node.observe()))
            .collect();
        let lineage = crate::resolver::resolve(session, &observations, &nodes)?;
        Graph::build(lineage, &self.snapshot.calls, &self.snapshot.nodes)
    }
}

impl Clone for MessageGraph {
    fn clone(&self) -> Self {
        Self::from_snapshot(self.snapshot.clone())
    }
}

impl PartialEq for MessageGraph {
    fn eq(&self, other: &Self) -> bool {
        self.snapshot == other.snapshot
    }
}

#[derive(Debug)]
struct Graph {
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
    Submitted(Box<str>),
    Reply(Message),
}

impl Graph {
    fn build(
        lineage: Resolved,
        calls: &BTreeMap<String, CallPath>,
        nodes: &BTreeMap<String, MessageNode>,
    ) -> Result<Self> {
        let mut outputs = Vec::with_capacity(calls.len());
        let mut messages = Vec::new();
        let mut inputs = HashMap::new();
        let mut edges = HashMap::new();
        let mut digests = HashMap::new();
        let mut pending = Vec::new();
        for entry in lineage.entries() {
            let call = &calls[&entry.id];
            let reset = entry.compaction.is_some() && entry.previous_response_id.is_none();
            let continuation = entry.parent.filter(|_| !reset);
            let submitted_from = if reset { 0 } else { entry.submitted_from };
            let (mut parent, from) = continuation.map_or((None, submitted_from), |index| {
                (outputs[index], submitted_from)
            });
            // The same submitted node can be attached to different response histories.
            let anchor = (parent, from);
            let mut path = call.tip.as_deref();
            for _ in from..call.length {
                let id = path.ok_or(Error::Invalid("missing submitted suffix"))?;
                if let Some(&index) = inputs.get(&(anchor, id)) {
                    parent = Some(index);
                    break;
                }
                pending.push(id);
                path = nodes[id].parent.as_deref();
            }
            while let Some(id) = pending.pop() {
                let digest = match digests.entry(id) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let mut message = serde_json::to_value(&nodes[id].message)?;
                        message.sort_all_objects();
                        *entry.insert(mpx_protocol::json::digest_counted(&message)?.0)
                    }
                };
                let index = *edges.entry((parent, digest)).or_insert_with(|| {
                    let index = messages.len();
                    messages.push(Node {
                        parent,
                        message: GraphMessage::Submitted(id.into()),
                    });
                    index
                });
                inputs.insert((anchor, id), index);
                parent = Some(index);
            }
            let input = parent;
            let reply = call
                .envelope
                .outcome
                .reply()
                .map(std::borrow::Cow::into_owned)
                .or_else(|| match &call.envelope.outcome {
                    CallOutcome::Interrupted {
                        partial: Some(partial),
                        ..
                    } => Some(partial.to_message()),
                    _ => None,
                })
                .map(|message| {
                    let index = messages.len();
                    messages.push(Node {
                        parent: input,
                        message: GraphMessage::Reply(message),
                    });
                    index
                });
            outputs.push(reply.or(input));
        }
        Ok(Self {
            lineage,
            outputs,
            messages,
        })
    }
}

#[cfg(test)]
mod tests {
    use mpx_protocol::{
        ApiError, ApiErrorKind, ContentBlock, Continuation, ModelRequest, ModelResponse, Role,
    };

    use super::*;
    use crate::{CallRecord, Locator, ThreadMetadata};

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
            .content(vec![ContentBlock::text(text)])
            .build()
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
        continued.request.continuation = Some(
            Continuation::builder()
                .previous_response_id("answer".into())
                .build(),
        );
        let mut other_continuation = continued.clone();
        other_continuation.id = "continued-b".into();
        other_continuation.request.continuation = Some(
            Continuation::builder()
                .previous_response_id("different".into())
                .build(),
        );
        let mut auxiliary = continued.clone();
        auxiliary.id = "aux".into();
        auxiliary.kind = CallKind::Auxiliary;
        let records = [ambiguous, continued, other_continuation, auxiliary, b, a];
        let graph = MessageGraph::from_snapshot(Snapshot::from_calls("session", records.clone())?);
        let resolved = graph.graph()?;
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
            graph.thread("continued")?.unwrap().messages(),
            [&input, &answer, &suffix]
        );
        let aux = graph.thread("aux")?.unwrap();
        assert_eq!(aux.messages(), [&suffix]);
        assert_eq!(aux.tips().len(), 0);
        assert_eq!(
            graph.thread("ambiguous")?.unwrap().messages().last(),
            Some(&&Message::text(Role::Assistant, "partial"))
        );
        assert!(graph.thread("missing")?.is_none());
        assert!(!graph.tips()?.any(|thread| thread.tip() == "aux"));
        assert!(graph.main()?.is_none());
        for record in records {
            assert_eq!(graph.snapshot().call(&record.id)?, Some(record));
        }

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
        let snapshot = Snapshot::from_calls("session", [source, linked, detached])?;
        let graph = MessageGraph::from_snapshot(snapshot);
        let linked = graph.thread("linked")?.unwrap();
        assert_eq!(linked.messages(), [&replacement]);
        let ThreadLink::Compaction {
            previous,
            compaction,
        } = linked.parent().unwrap()
        else {
            panic!("expected compaction link");
        };
        assert_eq!(previous.tip(), "source");
        let calls = linked.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(Some(compaction), calls[1].compaction);
        assert_eq!(
            calls[1].compaction.unwrap().source,
            Some(Locator::Reply {
                call: "source".to_owned(),
                block: Some(0),
            })
        );
        let detached = graph.thread("detached")?.unwrap();
        assert_eq!(detached.messages(), [&unmatched]);
        assert!(detached.parent().is_none());
        let root = detached.root();
        assert_eq!(root.id, "detached");
        assert!(root.compaction.unwrap().source.is_none());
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
            user_thread_matches_session: Some(true),
            ..ThreadMetadata::new("codex:session")
        });
        let mut child = call(
            "child",
            2,
            vec![],
            CallOutcome::complete(reply("worker-reply", "worker result")),
        );
        child.thread = Some(ThreadMetadata {
            labels: BTreeMap::from([
                ("kind".to_owned(), "thread_spawn".to_owned()),
                ("name".to_owned(), "Worker".to_owned()),
            ]),
            parent_thread_id: Some("codex:session".to_owned()),
            ..ThreadMetadata::new("codex:worker")
        });
        let follow_up = |id, sequence, response_id: &str| {
            let mut tail = call(id, sequence, vec![], CallOutcome::complete(reply(id, id)));
            tail.request.continuation = Some(
                Continuation::builder()
                    .previous_response_id(response_id.into())
                    .build(),
            );
            tail
        };
        let snapshot = Snapshot::from_calls(
            "session",
            [
                parent,
                child,
                follow_up("parent-left", 3, "launch"),
                follow_up("parent-right", 4, "launch"),
                follow_up("worker-later", 5, "worker-reply"),
            ],
        )?;
        let graph = MessageGraph::from_snapshot(snapshot);
        let worker = graph.thread("child")?.unwrap();
        assert_eq!(worker.label(), Some("Worker"));
        assert_eq!(worker.labels().unwrap()["kind"], "thread_spawn");
        let ThreadLink::Delegation {
            parent: delegate,
            launches,
        } = worker.parent().unwrap()
        else {
            panic!("expected delegation link");
        };
        let parent = graph.thread("parent")?.unwrap();
        assert_eq!(delegate.id(), parent.id());
        assert_eq!(delegate.tip(), "parent-right");
        assert_eq!(launches, []);
        assert_eq!(graph.tips()?.next().map(Thread::tip), Some("worker-later"));
        let worker_later = graph.thread("worker-later")?.unwrap();
        assert!(matches!(
            worker_later.parent(),
            Some(ThreadLink::Continuation(previous)) if previous.tip() == "child"
        ));
        let main = graph.main()?.unwrap();
        assert_eq!(main.tip(), "parent-right");
        assert!(main.is_main());
        assert!(!worker.is_main());
        let ThreadLink::Continuation(previous) = main.parent().unwrap() else {
            panic!("expected continuation link");
        };
        assert_eq!(previous.tip(), "parent");
        assert!(previous.parent().is_none());
        assert_eq!(
            main.calls().iter().map(|call| call.id).collect::<Vec<_>>(),
            ["parent", "parent-right"]
        );
        assert_eq!(
            delegate.tips().map(Thread::tip).collect::<Vec<_>>(),
            ["parent-right", "parent-left"]
        );
        assert_eq!(
            parent.tips().map(Thread::tip).collect::<Vec<_>>(),
            ["parent-right", "parent-left"]
        );
        assert_eq!(
            parent.worker_tips().map(Thread::tip).collect::<Vec<_>>(),
            ["worker-later"]
        );
        Ok(())
    }

    #[test]
    fn forked_worker_history_starts_at_child_boundary() -> Result<()> {
        let base = Message::text(Role::Developer, "base");
        let request = Message::text(Role::User, "parent request");
        let answer = Message::text(Role::Assistant, "parent answer");
        let inherited = Message::text(Role::User, "parent follow-up");
        let marker = Message::text(
            Role::Developer,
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
            user_thread_matches_session: Some(true),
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
            user_thread_matches_session: Some(true),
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
            parent_thread_id: Some("codex:main".to_owned()),
            ..ThreadMetadata::new("codex:worker")
        });

        let graph = MessageGraph::from_snapshot(Snapshot::from_calls(
            "session",
            [spawn, main_tail, worker],
        )?);
        let worker = graph.thread("worker")?.unwrap();

        assert_eq!(worker.root().submitted_from, 4);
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
}
