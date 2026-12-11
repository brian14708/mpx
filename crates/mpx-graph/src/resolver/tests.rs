//! Trajectory contracts over caller-supplied observations.

use std::{borrow::Cow, collections::BTreeMap};

use crate::{
    CallKind, Compaction, Locator, ObservedCall, ObservedMessageNode, Result, ThreadMetadata,
    ThreadRole, lineage::Resolved,
};
use mpx_protocol::{
    ContentBlock, Extensions, Message, Protocol, ReasoningSeal, Role, ToolArguments,
};
use proptest::prelude::*;

fn resolve<'a>(
    session: &str,
    calls: &[ObservedCall<'a>],
    nodes: &BTreeMap<&'a str, ObservedMessageNode<'a>>,
) -> Result<Resolved> {
    super::resolve(session, calls, nodes)
}

const fn call(id: &str, sequence: u64) -> ObservedCall<'_> {
    ObservedCall {
        id,
        sequence,
        kind: CallKind::Turn,
        agent: None,
        tip: None,
        length: 0,
        previous_response_id: None,
        response_id: None,
        reply: None,
        interrupted: false,
        user_agent: None,
        thread: None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BranchCall<'a> {
    id: &'a str,
    submitted_from: usize,
    compaction: Option<&'a Compaction>,
}

struct History<'a> {
    calls: Vec<BranchCall<'a>>,
    external_parent: Option<&'a str>,
}

impl Resolved {
    fn branch(&self, id: &str) -> Option<History<'_>> {
        let index = self.index(id)?;
        Some(History {
            calls: self
                .calls(index)
                .into_iter()
                .map(|entry| BranchCall {
                    id: &entry.id,
                    submitted_from: entry.submitted_from,
                    compaction: entry.compaction.as_deref(),
                })
                .collect(),
            external_parent: self.root(index).previous_response_id.as_deref(),
        })
    }

    fn tips(&self) -> impl ExactSizeIterator<Item = &str> {
        self.tip_indices()
            .iter()
            .map(|&index| self.entries()[index].id.as_str())
    }
}

fn submitted_offsets(branch: History<'_>) -> Vec<(&str, usize)> {
    branch
        .calls
        .into_iter()
        .map(|call| (call.id, call.submitted_from))
        .collect()
}

fn detached_start<'a>(branch: &History<'a>) -> Option<&'a str> {
    let root = branch.calls.first()?;
    root.compaction.map(|_| root.id)
}

fn observation(id: &str, parent: Option<&str>) -> Cow<'static, ThreadMetadata> {
    Cow::Owned(ThreadMetadata {
        role: parent.map_or(ThreadRole::Unspecified, |parent| ThreadRole::Delegated {
            parent: parent.to_owned(),
        }),
        ..ThreadMetadata::new(id)
    })
}

fn compaction_item() -> ContentBlock {
    ContentBlock::native(
        Protocol::Responses,
        serde_json::json!({"type": "compaction", "id": "cmp_1", "encrypted_content": "opaque"}),
        vec![],
    )
}

fn agent_message() -> Message {
    Message::builder()
        .role(Role::User)
        .content(vec![ContentBlock::native(
            Protocol::Responses,
            serde_json::json!({
                "type": "agent_message",
                "author": "/root",
                "recipient": "/root/worker",
                "content": [{"type":"input_text","text":"continue"}]
            }),
            vec![ContentBlock::text("continue")],
        )])
        .build()
}

fn responses_extra<const N: usize>(fields: [(&str, serde_json::Value); N]) -> Extensions {
    Extensions::from_wire_fields(Protocol::Responses, fields)
}

fn responses_message(replayed: bool) -> Message {
    let metadata = serde_json::json!({"turn_id":"turn"});
    let reasoning = if replayed {
        responses_extra([("id", serde_json::json!("reasoning-item"))])
    } else {
        responses_extra([
            (
                "internal_chat_message_metadata_passthrough",
                metadata.clone(),
            ),
            ("metadata", metadata),
        ])
    };
    let (reasoning_text, reasoning_summary, reasoning_seal) = if replayed {
        (
            String::new(),
            vec!["thinking".to_owned()],
            Some(
                ReasoningSeal::builder()
                    .protocol(Protocol::Responses)
                    .value("null")
                    .item_id("reasoning-item".to_owned())
                    .build(),
            ),
        )
    } else {
        ("thinking".to_owned(), vec![], None)
    };
    let text = if replayed {
        responses_extra([
            ("annotations", serde_json::json!([])),
            ("logprobs", serde_json::json!([])),
        ])
    } else {
        responses_extra([
            (
                "_mpx_message_part",
                serde_json::json!({"id":"message","index":0}),
            ),
            ("annotations", serde_json::json!([])),
            ("logprobs", serde_json::json!([])),
        ])
    };
    let tool_call = if replayed {
        responses_extra([
            ("id", serde_json::json!("call-item")),
            ("status", serde_json::json!("completed")),
        ])
    } else {
        responses_extra([
            ("id", serde_json::json!("call-item")),
            (
                "internal_chat_message_metadata_passthrough",
                serde_json::json!({"turn_id":"turn"}),
            ),
            ("metadata", serde_json::json!({"turn_id":"turn"})),
            ("status", serde_json::json!("in_progress")),
        ])
    };
    Message::builder()
        .role(Role::Assistant)
        .content(vec![
            ContentBlock::Reasoning {
                text: reasoning_text,
                summary: reasoning_summary,
                seal: reasoning_seal.map(Box::new),
                redacted: false,
                extensions: reasoning,
            },
            ContentBlock::Text {
                text: "answer".into(),
                extensions: text,
            },
            ContentBlock::ToolCall {
                id: "tool".into(),
                name: "exec".into(),
                arguments: ToolArguments::json(r#"{"cmd":"true"}"#),
                executor: mpx_protocol::ToolExecutor::Client,
                seal: None,
                extensions: tool_call,
            },
        ])
        .protocol(Protocol::Responses)
        .build()
}

#[test]
fn responses_stream_bookkeeping_does_not_prevent_replay_links() {
    let question = Message::text(Role::User, "question");
    let response = responses_message(false);
    let submitted = responses_message(true);
    let nodes = BTreeMap::from([
        ("question", node(None, question)),
        ("replay", node(Some("question"), submitted)),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("question"),
            length: 1,
            reply: Some(Cow::Borrowed(&response)),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("replay"),
            length: 2,
            ..call("second", 2)
        },
    ];

    let graph = resolve("session", &calls, &nodes).unwrap();
    let branch = graph.branch("second").unwrap();
    assert_eq!(submitted_offsets(branch), [("first", 0), ("second", 2)]);
}

#[test]
fn gemini_replay_links_signed_output_across_antigravity_rule_changes() {
    let base = Message::text(Role::System, "\n</skills>\n<cli_overrides>\n");
    let rules = Message::text(
        Role::System,
        "\n</skills>\n<user_rules>\nrules\n</user_rules>\n<cli_overrides>\n",
    );
    let question = Message::text(Role::User, "question");
    let assistant = |content| {
        Message::builder()
            .role(Role::Assistant)
            .protocol(Protocol::GenerateContent)
            .content(content)
            .build()
    };
    let tool = ContentBlock::ToolCall {
        id: "call".into(),
        name: "lookup".into(),
        arguments: ToolArguments::json("{}"),
        executor: mpx_protocol::ToolExecutor::Client,
        seal: Some(Box::new(ReasoningSeal::new(
            Protocol::GenerateContent,
            "tool-signature",
        ))),
        extensions: Extensions::new(),
    };
    let reasoning = ContentBlock::Reasoning {
        text: "thinking".into(),
        summary: Vec::new(),
        seal: None,
        redacted: false,
        extensions: Extensions::new(),
    };
    let signed_text = |text: &str, value| ContentBlock::Text {
        text: text.into(),
        extensions: Extensions::from_wire_fields(
            Protocol::GenerateContent,
            [("thoughtSignature", value)],
        ),
    };
    let nodes = BTreeMap::from([
        ("system", node(None, base)),
        ("question", node(Some("system"), question.clone())),
        ("rules", node(None, rules)),
        ("same-question", node(Some("rules"), question)),
        (
            "tool",
            node(Some("same-question"), assistant(vec![tool.clone()])),
        ),
        (
            "text",
            node(
                Some("tool"),
                assistant(vec![signed_text("answer", "signature")]),
            ),
        ),
        (
            "different",
            node(
                Some("tool"),
                assistant(vec![signed_text("answer", "other")]),
            ),
        ),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("question"),
            length: 2,
            reply: Some(Cow::Owned(assistant(vec![
                reasoning,
                tool,
                ContentBlock::text(""),
            ]))),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("tool"),
            length: 3,
            reply: Some(Cow::Owned(assistant(vec![
                ContentBlock::text("answer"),
                signed_text("", "signature"),
            ]))),
            ..call("second", 2)
        },
        ObservedCall {
            tip: Some("text"),
            length: 4,
            ..call("third", 3)
        },
        ObservedCall {
            tip: Some("different"),
            length: 4,
            ..call("different", 4)
        },
    ];

    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(
        submitted_offsets(graph.branch("third").unwrap()),
        [("first", 0), ("second", 3), ("third", 4)]
    );
    assert_eq!(graph.branch("different").unwrap().calls.len(), 2);
}

#[test]
fn gemini_replay_links_trailing_reasoning_seal_moved_onto_text() {
    let assistant = |content| {
        Message::builder()
            .role(Role::Assistant)
            .protocol(Protocol::GenerateContent)
            .content(content)
            .build()
    };
    let reasoning = |text: &str, seal: Option<&str>| ContentBlock::Reasoning {
        text: text.into(),
        summary: Vec::new(),
        seal: seal.map(|value| Box::new(ReasoningSeal::new(Protocol::GenerateContent, value))),
        redacted: false,
        extensions: Extensions::new(),
    };
    let signed_text = |text: &str, value| ContentBlock::Text {
        text: text.into(),
        extensions: Extensions::from_wire_fields(
            Protocol::GenerateContent,
            [("thoughtSignature", value)],
        ),
    };
    let nodes = BTreeMap::from([
        ("question", node(None, Message::text(Role::User, "question"))),
        (
            "echoed",
            node(
                Some("question"),
                assistant(vec![
                    reasoning("thinking", None),
                    signed_text("answer", "sig-1"),
                ]),
            ),
        ),
        (
            "followup",
            node(Some("echoed"), Message::text(Role::User, "next")),
        ),
        (
            "mismatched",
            node(
                Some("question"),
                assistant(vec![signed_text("answer", "sig-other")]),
            ),
        ),
        (
            "mismatched-followup",
            node(Some("mismatched"), Message::text(Role::User, "next")),
        ),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("question"),
            length: 1,
            reply: Some(Cow::Owned(assistant(vec![
                reasoning("thinking", None),
                ContentBlock::text("answer"),
                reasoning("", Some("sig-1")),
            ]))),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("followup"),
            length: 3,
            ..call("second", 2)
        },
        ObservedCall {
            tip: Some("mismatched-followup"),
            length: 3,
            ..call("other", 3)
        },
    ];

    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(
        submitted_offsets(graph.branch("second").unwrap()),
        [("first", 0), ("second", 2)]
    );
    assert_eq!(graph.branch("other").unwrap().calls.len(), 1);
}

#[test]
fn replay_links_when_client_drops_unsigned_reasoning_on_any_protocol() {
    let reasoning = ContentBlock::Reasoning {
        text: "private chain of thought".into(),
        summary: Vec::new(),
        seal: None,
        redacted: false,
        extensions: Extensions::new(),
    };
    let nodes = BTreeMap::from([
        ("question", node(None, Message::text(Role::User, "question"))),
        (
            "answer",
            node(
                Some("question"),
                Message::builder()
                    .role(Role::Assistant)
                    .protocol(Protocol::ChatCompletions)
                    .content(vec![ContentBlock::text("final answer")])
                    .build(),
            ),
        ),
        (
            "followup",
            node(Some("answer"), Message::text(Role::User, "next")),
        ),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("question"),
            length: 1,
            reply: Some(Cow::Owned(
                Message::builder()
                    .role(Role::Assistant)
                    .protocol(Protocol::ChatCompletions)
                    .content(vec![reasoning, ContentBlock::text("final answer")])
                    .build(),
            )),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("followup"),
            length: 3,
            ..call("second", 2)
        },
    ];

    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(
        submitted_offsets(graph.branch("second").unwrap()),
        [("first", 0), ("second", 2)]
    );
}

#[test]
fn future_response_ids_remain_external() {
    let calls = [
        ObservedCall {
            previous_response_id: Some("answer"),
            ..call("child", 1)
        },
        ObservedCall {
            response_id: Some("answer"),
            ..call("late", 2)
        },
        ObservedCall {
            response_id: Some("left"),
            previous_response_id: Some("right"),
            ..call("left", 3)
        },
        ObservedCall {
            response_id: Some("right"),
            previous_response_id: Some("left"),
            ..call("right", 4)
        },
    ];
    let graph = resolve("session", &calls, &BTreeMap::new()).unwrap();
    let child = graph.branch("child").unwrap();
    assert_eq!(child.external_parent, Some("answer"));
    assert_eq!(child.calls.len(), 1);

    let left = graph.branch("left").unwrap();
    assert_eq!(left.external_parent, Some("right"));
    assert_eq!(left.calls.len(), 1);

    let right = graph.branch("right").unwrap();
    assert_eq!(right.external_parent, Some("right"));
    assert_eq!(
        right.calls.iter().map(|call| call.id).collect::<Vec<_>>(),
        ["left", "right"]
    );
}

#[test]
fn an_earlier_reply_can_be_replayed_even_with_an_external_parent() {
    let earlier_reply = Message::text(Role::Assistant, "earlier reply");
    let later_reply = Message::text(Role::Assistant, "later reply");
    let nodes = BTreeMap::from([("echo", node(None, earlier_reply.clone()))]);
    let calls = [
        ObservedCall {
            previous_response_id: Some("later-response"),
            reply: Some(Cow::Borrowed(&earlier_reply)),
            ..call("earlier", 1)
        },
        ObservedCall {
            tip: Some("echo"),
            length: 1,
            response_id: Some("later-response"),
            reply: Some(Cow::Borrowed(&later_reply)),
            ..call("later", 2)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    let branch = graph.branch("earlier").unwrap();
    assert_eq!(branch.external_parent, Some("later-response"));
    assert_eq!(branch.calls.len(), 1);

    let branch = graph.branch("later").unwrap();
    assert_eq!(branch.external_parent, Some("later-response"));
    assert_eq!(
        branch.calls.iter().map(|call| call.id).collect::<Vec<_>>(),
        ["earlier", "later"]
    );
}

#[test]
fn explicit_continuation_keeps_a_new_turn_with_a_repeated_prompt() {
    let prompt = Message::text(Role::User, "Continue");
    let reply = Message::text(Role::Assistant, "I will continue.");
    let nodes = BTreeMap::from([("prompt", node(None, prompt))]);
    let calls = [
        ObservedCall {
            tip: Some("prompt"),
            length: 1,
            reply: Some(Cow::Borrowed(&reply)),
            response_id: Some("response"),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("prompt"),
            length: 1,
            previous_response_id: Some("response"),
            ..call("repeated", 2)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    let branch = graph.branch("repeated").unwrap();
    assert_eq!(submitted_offsets(branch), [("first", 0), ("repeated", 0)]);
}

#[test]
fn replays_use_only_earlier_replies_and_keep_ambiguous_rerolls_separate() {
    let first = Message::text(Role::Assistant, "first response");
    let answer = Message::text(Role::Assistant, "identical reroll");
    let nodes = BTreeMap::from([
        ("start", node(None, Message::text(Role::User, "start"))),
        ("first", node(Some("start"), first.clone())),
        (
            "next",
            node(Some("first"), Message::text(Role::User, "try")),
        ),
        ("echo", node(Some("next"), answer.clone())),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("echo"),
            length: 4,
            ..call("before", 0)
        },
        ObservedCall {
            tip: Some("start"),
            length: 1,
            reply: Some(Cow::Borrowed(&first)),
            ..call("origin", 1)
        },
        ObservedCall {
            tip: Some("next"),
            length: 3,
            reply: Some(Cow::Borrowed(&answer)),
            ..call("one", 2)
        },
        ObservedCall {
            tip: Some("echo"),
            length: 4,
            ..call("early", 3)
        },
        ObservedCall {
            tip: Some("next"),
            length: 3,
            reply: Some(Cow::Borrowed(&answer)),
            ..call("two", 4)
        },
        ObservedCall {
            tip: Some("echo"),
            length: 4,
            ..call("continued", 5)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(
        graph.tips().collect::<Vec<_>>(),
        ["continued", "two", "early", "before"]
    );
    assert_eq!(
        submitted_offsets(graph.branch("before").unwrap()),
        [("before", 0)]
    );
    assert_eq!(
        submitted_offsets(graph.branch("early").unwrap()),
        [("origin", 0), ("one", 2), ("early", 4)]
    );
    let branch = graph.branch("continued").unwrap();
    assert_eq!(branch.calls.len(), 1);
    assert_eq!(branch.calls[0].submitted_from, 0);
}

#[test]
fn native_compaction_links_by_item_id_and_keeps_an_explicit_parent() {
    let item = compaction_item();
    let replacement = Message::builder()
        .role(Role::Assistant)
        .content(vec![item])
        .build();
    let mut produced = replacement.clone();
    produced.content.insert(0, ContentBlock::text("metadata"));
    let nodes = BTreeMap::from([("item", node(None, replacement))]);
    let calls = [
        ObservedCall {
            reply: Some(Cow::Borrowed(&produced)),
            ..call("producer", 1)
        },
        ObservedCall {
            response_id: Some("other"),
            ..call("explicit", 2)
        },
        ObservedCall {
            tip: Some("item"),
            length: 1,
            ..call("reset", 3)
        },
        ObservedCall {
            tip: Some("item"),
            length: 1,
            previous_response_id: Some("other"),
            ..call("appended", 4)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    for (tip, parent) in [("reset", "producer"), ("appended", "explicit")] {
        let branch = graph.branch(tip).unwrap();
        assert_eq!(branch.calls[0].id, parent);
        assert_eq!(
            branch.calls[1].compaction,
            Some(&Compaction {
                summary: summary_at(tip, 0),
                context_end: 0,
                source: Some(reply_at("producer", 1)),
                trigger: None,
                boundary: Some(crate::CompactionBoundary::Replace),
                tokens_before: None,
                tokens_after: None,
                provenance: crate::Provenance::Inferred,
                extensions: Extensions::new(),
            })
        );
    }
}

#[test]
fn explicit_native_compaction_keeps_the_resolved_input_offset() {
    let prompt = Message::text(Role::User, "Start");
    let replacement = Message::builder()
        .role(Role::Assistant)
        .content(vec![compaction_item()])
        .build();
    let nodes = BTreeMap::from([
        ("start", node(None, prompt)),
        ("replacement", node(Some("start"), replacement.clone())),
        (
            "resume",
            node(Some("replacement"), Message::text(Role::User, "Continue")),
        ),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("start"),
            length: 1,
            response_id: Some("earlier-response"),
            reply: Some(Cow::Borrowed(&replacement)),
            ..call("earlier", 1)
        },
        ObservedCall {
            tip: Some("resume"),
            length: 3,
            previous_response_id: Some("earlier-response"),
            ..call("resume", 2)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    let branch = graph.branch("resume").unwrap();
    assert_eq!(branch.calls[1].submitted_from, 2);
    let compacted = branch.calls[1].compaction.unwrap();
    assert_eq!(compacted.summary, summary_at("resume", 1));
    assert_eq!(compacted.source, Some(reply_at("earlier", 0)));
}

fn summary_at(call: &str, message: usize) -> Locator {
    Locator::Input {
        call: call.to_owned(),
        message,
        block: Some(0),
    }
}

fn reply_at(call: &str, block: usize) -> Locator {
    Locator::Reply {
        call: call.to_owned(),
        block: Some(block),
    }
}

#[test]
fn conflicting_evidence_keeps_delegation_and_continuation_ambiguous() {
    let calls = [
        ObservedCall {
            response_id: Some("answer"),
            thread: Some(observation("main", None)),
            ..call("main", 1)
        },
        ObservedCall {
            response_id: Some("unknown"),
            previous_response_id: Some("answer"),
            ..call("unknown", 2)
        },
        ObservedCall {
            thread: Some(observation("worker", Some("main"))),
            previous_response_id: Some("unknown"),
            ..call("worker", 4)
        },
        ObservedCall {
            thread: Some(observation("other", None)),
            ..call("other", 3)
        },
        ObservedCall {
            thread: Some(observation("worker", Some("other"))),
            ..call("worker-later", 5)
        },
    ];
    let graph = resolve("session", &calls, &BTreeMap::new()).unwrap();
    assert_eq!(graph.thread_for_call("unknown"), None);
    let worker = graph.thread_for_call("worker-later").unwrap();
    assert_eq!(worker.id, "worker");
    assert!(worker.parent.is_none());
    assert_eq!(
        graph.branch("worker").unwrap().external_parent,
        Some("unknown")
    );
    assert_eq!(
        graph.branch("unknown").unwrap().external_parent,
        Some("answer")
    );
}

#[test]
fn deepest_observed_reply_wins_and_interrupted_calls_are_not_graph_tips() {
    let question = Message::text(Role::User, "question");
    let first = Message::text(Role::Assistant, "first");
    let second = Message::text(Role::Assistant, "second");
    let follow = Message::text(Role::User, "follow-up");
    let nodes = BTreeMap::from([
        ("q", node(None, question)),
        ("a", node(Some("q"), first.clone())),
        ("b", node(Some("a"), second.clone())),
        ("r", node(Some("b"), follow)),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("q"),
            length: 1,
            reply: Some(Cow::Borrowed(&first)),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("a"),
            length: 2,
            reply: Some(Cow::Borrowed(&second)),
            ..call("second", 2)
        },
        ObservedCall {
            tip: Some("b"),
            length: 3,
            interrupted: true,
            ..call("interrupted", 3)
        },
        ObservedCall {
            tip: Some("r"),
            length: 4,
            ..call("final", 4)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(graph.tips().collect::<Vec<_>>(), ["final"]);
    assert_eq!(graph.branch("interrupted").unwrap().calls.len(), 3);
    assert_eq!(
        submitted_offsets(graph.branch("final").unwrap()),
        [("first", 0), ("second", 2), ("final", 3)]
    );
}

#[test]
fn interrupted_tail_does_not_hide_the_last_completed_tip() {
    let question = Message::text(Role::User, "question");
    let answer = Message::text(Role::Assistant, "answer");
    let nodes = BTreeMap::from([
        ("q", node(None, question)),
        ("a", node(Some("q"), answer.clone())),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("q"),
            length: 1,
            reply: Some(Cow::Borrowed(&answer)),
            ..call("complete", 1)
        },
        ObservedCall {
            tip: Some("a"),
            length: 2,
            interrupted: true,
            ..call("interrupted", 2)
        },
    ];

    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(graph.tips().collect::<Vec<_>>(), ["complete"]);
}

#[test]
fn replay_matching_keeps_extension_fields_significant() {
    let question = Message::text(Role::User, "question");
    let first_extra = Extensions::from_wire_fields(
        Protocol::Messages,
        [("cache", serde_json::json!("first"))],
    );
    let second_extra = Extensions::from_wire_fields(
        Protocol::Messages,
        [("cache", serde_json::json!("second"))],
    );
    let first_reply = Message::builder()
        .role(Role::Assistant)
        .content(vec![ContentBlock::Text {
            text: "same visible reply".into(),
            extensions: first_extra,
        }])
        .build();
    let echoed_reply = Message::builder()
        .role(Role::Assistant)
        .content(vec![ContentBlock::Text {
            text: "same visible reply".into(),
            extensions: second_extra,
        }])
        .build();
    let nodes = BTreeMap::from([
        ("question", node(None, question)),
        ("echo", node(Some("question"), echoed_reply)),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("question"),
            length: 1,
            reply: Some(Cow::Owned(first_reply)),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("echo"),
            length: 2,
            ..call("echo", 2)
        },
    ];

    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(graph.tips().collect::<Vec<_>>(), ["echo", "first"]);
    assert_eq!(graph.branch("echo").unwrap().calls.len(), 1);
}

#[test]
fn replay_matching_keeps_agent_input_in_the_request_prefix() {
    let question = Message::text(Role::User, "question");
    let reply = Message::text(Role::Assistant, "working");
    let task = agent_message();
    let nodes = BTreeMap::from([
        ("question", node(None, question)),
        ("task", node(Some("question"), task.clone())),
        ("echo", node(Some("task"), reply.clone())),
        ("new-task", node(Some("echo"), task)),
    ]);
    for previous_response_id in [None, Some("first-response")] {
        let calls = [
            ObservedCall {
                tip: Some("task"),
                length: 2,
                reply: Some(Cow::Borrowed(&reply)),
                response_id: Some("first-response"),
                agent: Some("codex"),
                ..call("first", 1)
            },
            ObservedCall {
                tip: Some("new-task"),
                length: 4,
                previous_response_id,
                reply: Some(Cow::Owned(Message::text(Role::Assistant, "done"))),
                agent: Some("codex"),
                ..call("next", 2)
            },
        ];

        let graph = resolve("session", &calls, &nodes).unwrap();
        assert_eq!(graph.tips().collect::<Vec<_>>(), ["next"]);
        assert_eq!(
            submitted_offsets(graph.branch("next").unwrap()),
            [("first", 0), ("next", 3)]
        );
    }
}

#[test]
fn agent_message_after_a_replay_remains_submitted_input() {
    let question = Message::text(Role::User, "question");
    let reply = Message::text(Role::Assistant, "working");
    let nodes = BTreeMap::from([
        ("question", node(None, question)),
        ("echo", node(Some("question"), reply.clone())),
        ("task", node(Some("echo"), agent_message())),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("question"),
            length: 1,
            reply: Some(Cow::Borrowed(&reply)),
            agent: Some("claude"),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("task"),
            length: 3,
            reply: Some(Cow::Owned(Message::text(Role::Assistant, "done"))),
            agent: Some("claude"),
            ..call("next", 2)
        },
    ];

    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(graph.tips().collect::<Vec<_>>(), ["next"]);
    assert_eq!(
        submitted_offsets(graph.branch("next").unwrap()),
        [("first", 0), ("next", 2)]
    );
}

#[test]
fn compaction_inherits_the_thread_and_requires_a_unique_summarizer() {
    let prompt = Message::text(
        Role::User,
        "You have been working on the task described above but have not yet completed it. Wrap your response in <summary></summary> tags.",
    );
    let summary = Message::text(Role::Assistant, "<summary>Captured progress</summary>");
    let context = Message::text(
        Role::User,
        "<CONTEXT_SUMMARY>Client context\nCaptured progress\n</CONTEXT_SUMMARY>",
    );
    let reply = Message::text(Role::Assistant, "Resumed reply");
    let nodes = BTreeMap::from([
        ("prompt", node(None, prompt)),
        ("context", node(None, context)),
        ("echo", node(Some("context"), reply.clone())),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("prompt"),
            length: 1,
            reply: Some(Cow::Borrowed(&summary)),
            thread: Some(observation("main", None)),
            kind: CallKind::Compaction,
            ..call("summarizer", 1)
        },
        ObservedCall {
            tip: Some("context"),
            length: 1,
            reply: Some(Cow::Borrowed(&reply)),
            ..call("resumed", 3)
        },
        ObservedCall {
            tip: Some("echo"),
            length: 2,
            ..call("tail", 4)
        },
        ObservedCall {
            tip: Some("prompt"),
            length: 1,
            reply: Some(Cow::Borrowed(&summary)),
            kind: CallKind::Compaction,
            ..call("duplicate", 2)
        },
    ];
    let graph = resolve("session", &calls[..3], &nodes).unwrap();
    assert_eq!(
        graph.thread_for_call("tail").map(|thread| thread.id),
        Some("main")
    );
    assert_eq!(graph.tips().collect::<Vec<_>>(), ["tail"]);
    assert_eq!(detached_start(&graph.branch("tail").unwrap()), None);
    let branch = graph.branch("tail").unwrap();
    assert_eq!(
        branch
            .calls
            .iter()
            .map(|entry| (
                entry.id,
                entry.submitted_from,
                entry.compaction.map(|context| &context.summary)
            ))
            .collect::<Vec<_>>(),
        [
            ("summarizer", 0, None),
            ("resumed", 0, Some(&summary_at("resumed", 0))),
            ("tail", 2, None)
        ]
    );

    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(
        detached_start(&graph.branch("tail").unwrap()),
        Some("resumed")
    );
    assert_eq!(graph.thread_for_call("tail"), None);
    assert_eq!(graph.branch("tail").unwrap().calls.len(), 2);
}

const fn node(parent: Option<&str>, message: Message) -> ObservedMessageNode<'_> {
    ObservedMessageNode {
        parent,
        message: Cow::Owned(message),
    }
}

const CODEX_SUMMARY: &str = concat!(
    "Another language model started to solve this problem and produced a summary of its thinking process. ",
    "You also have access to the state of the tools that were used by that language model. ",
    "Use this to build on the work that has already been done and avoid duplicating work. ",
    "Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:"
);

#[test]
fn a_known_agent_uses_its_own_summary_format() {
    let nodes = BTreeMap::from([
        (
            "antigravity",
            node(
                None,
                Message::text(Role::User, "<CONTEXT_SUMMARY>Progress</CONTEXT_SUMMARY>"),
            ),
        ),
        (
            "claude",
            node(
                None,
                Message::text(
                    Role::User,
                    "This session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.\nProgress",
                ),
            ),
        ),
        (
            "quoted",
            node(
                Some("claude"),
                Message::text(Role::User, format!("{CODEX_SUMMARY}\nQuoted format")),
            ),
        ),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("antigravity"),
            length: 1,
            thread: Some(observation("codex:main", None)),
            ..call("codex", 1)
        },
        ObservedCall {
            tip: Some("antigravity"),
            length: 1,
            ..call("unidentified", 2)
        },
        ObservedCall {
            tip: Some("quoted"),
            length: 2,
            thread: Some(observation("claude:worker", None)),
            user_agent: Some("Codex-TUI/fixture"),
            ..call("claude", 3)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(
        graph.tips().collect::<Vec<_>>(),
        ["claude", "unidentified", "codex"]
    );
    assert!(graph.branch("codex").unwrap().calls[0].compaction.is_none());
    assert!(
        graph.branch("unidentified").unwrap().calls[0]
            .compaction
            .is_some()
    );
    let context = graph.branch("claude").unwrap().calls[0].compaction.unwrap();
    assert_eq!(context.summary, summary_at("claude", 0));
}

#[test]
fn compaction_summary_matching_requires_the_complete_body() {
    let prompt = Message::text(
        Role::User,
        "Your task is to create a detailed summary of the conversation so far",
    );
    let summary = Message::text(Role::Assistant, "<summary>Progress</summary>");
    let replacement = Message::text(
        Role::User,
        concat!(
            "This session is being continued from a previous conversation that ran out of context. ",
            "The summary below covers the earlier portion of the conversation.\n",
            "Earlier progress Progress with more detail",
        ),
    );
    let nodes = BTreeMap::from([
        ("prompt", node(None, prompt)),
        ("replacement", node(None, replacement)),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("prompt"),
            length: 1,
            reply: Some(Cow::Owned(summary)),
            user_agent: Some("claude-cli/1.0"),
            kind: CallKind::Compaction,
            ..call("summarizer", 1)
        },
        ObservedCall {
            tip: Some("replacement"),
            length: 1,
            user_agent: Some("claude-cli/1.0"),
            ..call("resume", 2)
        },
    ];

    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(graph.tips().collect::<Vec<_>>(), ["resume", "summarizer"]);
    assert_eq!(
        detached_start(&graph.branch("resume").unwrap()),
        Some("resume")
    );
    assert!(
        graph.branch("resume").unwrap().calls[0]
            .compaction
            .unwrap()
            .source
            .is_none()
    );
}

#[test]
fn codex_compaction_follows_retained_context_and_has_a_detached_fallback() {
    let mut reply = Message::text(Role::Assistant, "Fixture summary");
    reply.content.insert(0, ContentBlock::reasoning());
    let prompt = Message::text(
        Role::User,
        "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary.",
    );
    let handoff = format!("{CODEX_SUMMARY}\nFixture summary");
    let nodes = BTreeMap::from([
        ("prompt", node(None, prompt)),
        (
            "instructions",
            node(None, Message::text(Role::System, "Fixture instructions")),
        ),
        (
            "retained",
            node(
                Some("instructions"),
                Message::text(Role::User, "Retained prompt"),
            ),
        ),
        (
            "summary",
            node(Some("retained"), Message::text(Role::User, handoff.clone())),
        ),
        (
            "new",
            node(
                Some("summary"),
                Message::text(Role::User, "Resume the fixture"),
            ),
        ),
        (
            "reply",
            node(Some("new"), Message::text(Role::Assistant, "Resumed reply")),
        ),
        ("quote", node(None, Message::text(Role::Tool, handoff))),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("prompt"),
            length: 1,
            reply: Some(Cow::Owned(reply)),
            thread: Some(observation("codex:main", None)),
            kind: CallKind::Compaction,
            ..call("summarizer", 1)
        },
        ObservedCall {
            tip: Some("new"),
            length: 4,
            reply: Some(Cow::Owned(Message::text(Role::Assistant, "Resumed reply"))),
            thread: Some(observation("codex:main", None)),
            ..call("resume", 2)
        },
        ObservedCall {
            tip: Some("reply"),
            length: 5,
            thread: Some(observation("codex:main", None)),
            ..call("latest", 3)
        },
        ObservedCall {
            tip: Some("quote"),
            length: 1,
            ..call("quoted", 4)
        },
    ];
    let fallback = resolve("session", &calls[1..], &nodes).unwrap();
    assert_eq!(
        detached_start(&fallback.branch("latest").unwrap()),
        Some("resume")
    );
    assert_eq!(fallback.branch("quoted").unwrap().calls[0].compaction, None);

    let linked = resolve("session", &calls, &nodes).unwrap();
    let branch = linked.branch("latest").unwrap();
    assert_eq!(
        branch
            .calls
            .iter()
            .map(|entry| (
                entry.id,
                entry.submitted_from,
                entry.compaction.map(|context| &context.summary)
            ))
            .collect::<Vec<_>>(),
        [
            ("summarizer", 0, None),
            ("resume", 0, Some(&summary_at("resume", 2))),
            ("latest", 5, None)
        ]
    );
    assert_eq!(
        branch.calls[1].compaction.unwrap().source,
        Some(reply_at("summarizer", 1))
    );
    assert_eq!(detached_start(&branch), None);
}

#[test]
fn compaction_keeps_a_replayed_prefix_and_separates_the_summary_source() {
    let answer = Message::text(Role::Assistant, "Prior reply");
    let nodes = BTreeMap::from([
        ("start", node(None, Message::text(Role::User, "Start"))),
        ("echo", node(Some("start"), answer.clone())),
        (
            "prompt",
            node(
                Some("echo"),
                Message::text(
                    Role::User,
                    "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a summary.",
                ),
            ),
        ),
        (
            "summary",
            node(
                Some("echo"),
                Message::text(Role::User, format!("{CODEX_SUMMARY}\nFollow-up summary")),
            ),
        ),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("start"),
            length: 1,
            reply: Some(Cow::Owned(answer)),
            ..call("before", 1)
        },
        ObservedCall {
            tip: Some("summary"),
            length: 3,
            ..call("resume", 3)
        },
        ObservedCall {
            tip: Some("prompt"),
            length: 3,
            reply: Some(Cow::Owned(Message::text(
                Role::Assistant,
                "Follow-up summary",
            ))),
            kind: CallKind::Compaction,
            ..call("summarizer", 2)
        },
    ];
    for (included, parent, source) in [
        (&calls[..2], "before", None),
        (
            calls.as_slice(),
            "summarizer",
            Some(reply_at("summarizer", 0)),
        ),
    ] {
        let graph = resolve("session", included, &nodes).unwrap();
        let branch = graph.branch("resume").unwrap();
        assert_eq!(branch.calls[branch.calls.len() - 2].id, parent);
        let resumed = branch.calls.last().unwrap();
        assert_eq!(resumed.submitted_from, 0);
        let context = resumed.compaction.unwrap();
        assert_eq!(context.context_end, 2);
        assert_eq!(context.source, source);
    }
}

#[test]
fn summary_like_text_in_an_explicit_continuation_keeps_retained_history() {
    let resumed_reply = Message::text(Role::Assistant, "Resumed reply");
    let nodes = BTreeMap::from([
        ("start", node(None, Message::text(Role::User, "Old input"))),
        (
            "old-echo",
            node(Some("start"), Message::text(Role::Assistant, "Old reply")),
        ),
        (
            "summary",
            node(
                None,
                Message::text(Role::User, format!("{CODEX_SUMMARY}\nNew context")),
            ),
        ),
        (
            "full-summary",
            node(
                Some("old-echo"),
                Message::text(Role::User, format!("{CODEX_SUMMARY}\nNew context")),
            ),
        ),
        (
            "resumed-echo",
            node(Some("full-summary"), resumed_reply.clone()),
        ),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("start"),
            length: 1,
            response_id: Some("old-response"),
            reply: Some(Cow::Owned(Message::text(Role::Assistant, "Old reply"))),
            ..call("before", 1)
        },
        ObservedCall {
            tip: Some("summary"),
            length: 1,
            previous_response_id: Some("old-response"),
            reply: Some(Cow::Owned(resumed_reply)),
            ..call("resume", 2)
        },
        ObservedCall {
            tip: Some("resumed-echo"),
            length: 4,
            ..call("replay", 3)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(graph.tips().collect::<Vec<_>>(), ["replay"]);
    let branch = graph.branch("replay").unwrap();
    assert_eq!(
        branch
            .calls
            .iter()
            .map(|entry| (entry.id, entry.submitted_from, entry.compaction.is_some()))
            .collect::<Vec<_>>(),
        [
            ("before", 0, false),
            ("resume", 0, false),
            ("replay", 4, false)
        ]
    );
}

#[test]
fn claude_compaction_links_only_the_unique_summary_in_the_same_thread() {
    let retained = Message::text(Role::Assistant, "Reply retained across the reset");
    let summary = concat!(
        "This session is being continued from a previous conversation that ran out of context. ",
        "The summary below covers the earlier portion of the conversation.",
        "\n\nFixture summary\n\nClient footer.",
    );
    let nodes = BTreeMap::from([
        (
            "before",
            node(None, Message::text(Role::User, "Start the fixture")),
        ),
        (
            "prompt",
            node(
                Some("before"),
                Message::text(Role::User, "Summarize progress"),
            ),
        ),
        ("retained-reply", node(Some("summary"), retained.clone())),
        ("summary", node(None, Message::text(Role::User, summary))),
        (
            "next",
            node(
                Some("retained-reply"),
                Message::text(Role::User, "Resume the fixture"),
            ),
        ),
        (
            "follow-up",
            node(Some("next"), Message::text(Role::User, "Follow-up")),
        ),
    ]);
    let mut calls = [
        ObservedCall {
            tip: Some("before"),
            length: 1,
            reply: Some(Cow::Borrowed(&retained)),
            thread: Some(observation("main", None)),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("prompt"),
            length: 2,
            reply: Some(Cow::Owned(Message::text(
                Role::Assistant,
                "<analysis>Fixture private draft</analysis>\n<summary>\nFixture summary\n</summary>",
            ))),
            thread: Some(observation("main", None)),
            kind: CallKind::Compaction,
            agent: Some("claude"),
            ..call("summarizer", 2)
        },
        ObservedCall {
            tip: Some("follow-up"),
            length: 4,
            ..call("resume", 3)
        },
    ];
    let linked = resolve("session", &calls, &nodes).unwrap();
    let branch = linked.branch("resume").unwrap();
    assert_eq!(
        branch
            .calls
            .iter()
            .map(|entry| (entry.id, entry.submitted_from, entry.compaction))
            .collect::<Vec<_>>(),
        [
            ("summarizer", 0, None),
            (
                "resume",
                0,
                Some(&Compaction {
                    summary: summary_at("resume", 0),
                    context_end: 1,
                    source: Some(reply_at("summarizer", 0)),
                    trigger: None,
                    boundary: Some(crate::CompactionBoundary::Replace),
                    tokens_before: None,
                    tokens_after: None,
                    provenance: crate::Provenance::Inferred,
                    extensions: Extensions::new(),
                })
            )
        ]
    );
    let linked_thread = linked.thread_for_call("resume").unwrap();
    assert_eq!(linked_thread.id, "main");

    calls[2].thread = Some(observation("worker", None));
    let fallback = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(
        detached_start(&fallback.branch("resume").unwrap()),
        Some("resume")
    );
    let detached_thread = fallback.thread_for_call("resume").unwrap();
    assert_eq!(detached_thread.id, "worker");
    let branch = fallback.branch("resume").unwrap();
    let context = branch.calls[0].compaction.unwrap();
    assert_eq!(context.context_end, 1);
    assert!(context.source.is_none());
}

fn bash(args: &str) -> Message {
    Message::builder()
        .role(Role::Assistant)
        .content(vec![ContentBlock::tool_call(
            "fixture-tool",
            "Bash",
            ToolArguments::json(args),
        )])
        .build()
}

#[test]
fn claude_bash_replay_only_elides_the_captured_default_directory() {
    let nodes = BTreeMap::from([
        (
            "cwd",
            node(
                None,
                Message::text(
                    Role::System,
                    " - Primary working directory: /fixture/project",
                ),
            ),
        ),
        (
            "echo",
            node(
                Some("cwd"),
                bash(r#"{ "timeout": 1000, "command": "printf fixture" }"#),
            ),
        ),
        (
            "changed",
            node(
                Some("cwd"),
                bash(r#"{"command":"printf another","timeout":1000}"#),
            ),
        ),
        (
            "changed-timeout",
            node(
                Some("cwd"),
                bash(r#"{"command":"printf fixture","timeout":2000}"#),
            ),
        ),
        (
            "other-cwd",
            node(
                None,
                Message::text(Role::System, " - Primary working directory: /fixture/other"),
            ),
        ),
        (
            "mismatched-cwd",
            node(
                Some("other-cwd"),
                bash(r#"{"command":"printf fixture","timeout":1000}"#),
            ),
        ),
    ]);
    let reply = bash(r#"{"command":"cd /fixture/project && printf fixture","timeout":1000}"#);
    let echo = |id: &'static str, tip: &'static str, sequence| ObservedCall {
        tip: Some(tip),
        length: 2,
        user_agent: Some("claude-cli/fixture"),
        ..call(id, sequence)
    };
    let calls = [
        ObservedCall {
            tip: Some("cwd"),
            length: 1,
            reply: Some(Cow::Borrowed(&reply)),
            user_agent: Some("claude-cli/fixture"),
            ..call("first", 1)
        },
        echo("replay", "echo", 2),
        echo("different-command", "changed", 3),
        echo("different-timeout", "changed-timeout", 4),
        ObservedCall {
            user_agent: Some("other-client/fixture"),
            ..echo("other-client", "echo", 5)
        },
        ObservedCall {
            tip: Some("other-cwd"),
            length: 1,
            reply: Some(Cow::Borrowed(&reply)),
            user_agent: Some("claude-cli/fixture"),
            ..call("other-cwd", 6)
        },
        echo("mismatched-cwd", "mismatched-cwd", 7),
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    let branch = graph.branch("replay").unwrap();
    assert_eq!(submitted_offsets(branch), [("first", 0), ("replay", 2)]);
    for id in [
        "different-command",
        "different-timeout",
        "other-client",
        "mismatched-cwd",
    ] {
        let branch = graph.branch(id).unwrap();
        assert_eq!(branch.calls.len(), 1, "unexpected parent of {id}");
    }
}

proptest! {
    #[test]
    fn only_earlier_duplicate_response_ids_make_a_reference_ambiguous(
        sequences in prop::collection::vec(any::<u64>(), 2..8),
        child_sequence in any::<u64>(),
    ) {
        let ids: Vec<_> = (0..sequences.len()).map(|i| format!("parent-{i}")).collect();
        let mut calls: Vec<_> = ids.iter().zip(sequences)
            .map(|(id, sequence)| ObservedCall { response_id: Some("shared"), ..call(id, sequence) })
            .collect();
        calls.push(ObservedCall { previous_response_id: Some("shared"), ..call("child", child_sequence) });
        let graph = resolve( "session", &calls, &BTreeMap::new())?;
        let branch = graph.branch("child").unwrap();
        let eligible: Vec<_> = calls.iter()
            .filter(|call| call.response_id.is_some() && call.order() < (child_sequence, "child"))
            .collect();
        if let [parent] = eligible.as_slice() {
            prop_assert_eq!(branch.external_parent, None);
            prop_assert_eq!(branch.calls[0].id, parent.id);
            prop_assert_eq!(branch.calls.len(), 2);
            prop_assert_eq!(graph.tips().len(), calls.len() - 1);
        } else {
            prop_assert_eq!(branch.external_parent, Some("shared"));
            prop_assert_eq!(branch.calls.len(), 1);
            prop_assert_eq!(graph.tips().len(), calls.len());
        }
    }
}
