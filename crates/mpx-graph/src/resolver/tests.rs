//! Trajectory contracts over caller-supplied observations.

use std::{borrow::Cow, collections::BTreeMap};

use super::resolve;
use crate::{
    CallKind, Compaction, Locator, ObservedCall, ObservedMessageNode, ThreadMetadata, ThreadRole,
    lineage::{Resolved, call},
};
use mpx_model::{Block, Extensions, Message, Protocol, ReasoningSeal, Role, ToolArguments};
use proptest::prelude::*;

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
        let mut calls: Vec<_> = self
            .calls_rev(index)
            .map(|entry| BranchCall {
                id: &entry.id,
                submitted_from: entry.submitted_from,
                compaction: entry.compaction.as_deref(),
            })
            .collect();
        calls.reverse();
        Some(History {
            calls,
            external_parent: self.root(index).previous_response_id.as_deref(),
        })
    }

    fn tips(&self) -> impl ExactSizeIterator<Item = &str> {
        self.tip_indices(crate::TipPolicy::Conversation)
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

fn compaction_item() -> Block {
    Block::native(
        Protocol::Responses,
        serde_json::json!({"type": "compaction", "id": "cmp_1", "encrypted_content": "opaque"}),
        vec![],
    )
}

fn agent_message() -> Message {
    Message::builder()
        .role(Role::User)
        .content(vec![Block::native(
            Protocol::Responses,
            serde_json::json!({
                "type": "agent_message",
                "author": "/root",
                "recipient": "/root/worker",
                "content": [{"type":"input_text","text":"continue"}]
            }),
            vec![Block::text("continue")],
        )])
        .build()
}

#[test]
fn responses_wire_metadata_does_not_prevent_replay_links() {
    let assistant = |content| {
        Message::builder()
            .role(Role::Assistant)
            .protocol(Protocol::Responses)
            .content(content)
            .build()
    };
    let tool_call = Block::tool_call("tool", "lookup", r#"{"query":"weather"}"#);
    let mut captured_tool_call = tool_call.clone();
    captured_tool_call
        .extensions_mut()
        .unwrap()
        .insert_wire_field(
            Protocol::Responses,
            "encrypted_function_args",
            serde_json::json!(["opaque"]),
        );
    let reply = assistant(vec![Block::text("I'll check."), captured_tool_call]);
    let echoed_reply = assistant(vec![
        {
            let mut block = mpx_model::ReasoningBlock::new(String::new(), vec!["checking".into()]);
            block
                .set_seal(Some(Box::new(ReasoningSeal::new(
                    Protocol::Responses,
                    "opaque",
                ))))
                .unwrap();
            Block::Reasoning(block)
        },
        Block::text("I'll check."),
        tool_call,
    ]);
    let tool_result = Message::builder()
        .role(Role::Tool)
        .content(vec![Block::tool_result(
            "tool",
            mpx_model::ToolOutput::text("Sunny"),
        )])
        .build();
    let nodes = BTreeMap::from([
        (
            "question",
            node(None, Message::text(Role::User, "What's the weather?")),
        ),
        ("echo", node(Some("question"), echoed_reply)),
        ("result", node(Some("echo"), tool_result)),
    ]);
    let calls = [
        ObservedCall {
            tip: Some("question"),
            length: 1,
            reply: Some(Cow::Borrowed(&reply)),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("result"),
            length: 3,
            ..call("second", 2)
        },
    ];

    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(graph.tips().collect::<Vec<_>>(), ["second"]);
    assert_eq!(
        submitted_offsets(graph.branch("second").unwrap()),
        [("first", 0), ("second", 2)]
    );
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
    let tool = Block::ToolCall(mpx_model::ToolCallBlock {
        id: "call".into(),
        name: mpx_model::ToolName::new("lookup"),
        arguments: ToolArguments::json("{}"),
        executor: mpx_model::ToolExecutor::Client,
        seal: Some(Box::new(ReasoningSeal::new(
            Protocol::GenerateContent,
            "tool-signature",
        ))),
        extensions: Extensions::new(),
    });
    let reasoning = {
        let mut block = mpx_model::ReasoningBlock::new("thinking", Vec::new());
        block.set_seal(None).unwrap();
        Block::Reasoning(block)
    };
    let signed_text = |text: &str, value| {
        Block::Text(
            mpx_model::TextBlock::new(text).with_extensions(Extensions::from_wire_fields(
                Protocol::GenerateContent,
                [("thoughtSignature", value)],
            )),
        )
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
                Block::text(""),
            ]))),
            ..call("first", 1)
        },
        ObservedCall {
            tip: Some("tool"),
            length: 3,
            reply: Some(Cow::Owned(assistant(vec![
                Block::text("answer"),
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
    let reasoning = |text: &str, seal: Option<&str>| {
        let mut block = mpx_model::ReasoningBlock::new(text, Vec::new());
        block
            .set_seal(
                seal.map(|value| Box::new(ReasoningSeal::new(Protocol::GenerateContent, value))),
            )
            .unwrap();
        Block::Reasoning(block)
    };
    let signed_text = |text: &str, value| {
        Block::Text(
            mpx_model::TextBlock::new(text).with_extensions(Extensions::from_wire_fields(
                Protocol::GenerateContent,
                [("thoughtSignature", value)],
            )),
        )
    };
    let nodes = BTreeMap::from([
        (
            "question",
            node(None, Message::text(Role::User, "question")),
        ),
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
                Block::text("answer"),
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
    let reasoning = {
        let mut block = mpx_model::ReasoningBlock::new("private chain of thought", Vec::new());
        block.set_seal(None).unwrap();
        Block::Reasoning(block)
    };
    let nodes = BTreeMap::from([
        (
            "question",
            node(None, Message::text(Role::User, "question")),
        ),
        (
            "answer",
            node(
                Some("question"),
                Message::builder()
                    .role(Role::Assistant)
                    .protocol(Protocol::ChatCompletions)
                    .content(vec![Block::text("final answer")])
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
                    .content(vec![reasoning, Block::text("final answer")])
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
    produced.content.insert(0, Block::text("metadata"));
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
                marker: marker_at(tip, 0),
                context_end: 0,
                source: Some(reply_at("producer", 1)),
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
    assert_eq!(compacted.marker, marker_at("resume", 1));
    assert_eq!(compacted.source, Some(reply_at("earlier", 0)));
}

fn marker_at(call: &str, message: usize) -> Locator {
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
                entry.compaction.map(|context| &context.marker)
            ))
            .collect::<Vec<_>>(),
        [
            ("summarizer", 0, None),
            ("resumed", 0, Some(&marker_at("resumed", 0))),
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
fn codex_compaction_ignores_empty_standalone_reasoning_text_items() {
    let summary = Message::builder()
        .role(Role::Assistant)
        .content(vec![
            Block::reasoning("thinking"),
            Block::native(
                Protocol::Responses,
                serde_json::json!({"type":"reasoning_text","text":""}),
                vec![],
            ),
            Block::text("Progress"),
        ])
        .build();
    let nodes = BTreeMap::from([
        ("prompt", node(None, Message::user("Summarize"))),
        (
            "handoff",
            node(None, Message::user(format!("{CODEX_SUMMARY}\nProgress"))),
        ),
    ]);
    let calls = [
        ObservedCall {
            kind: CallKind::Compaction,
            agent: Some("codex"),
            thread: Some(observation("codex:main", None)),
            tip: Some("prompt"),
            length: 1,
            reply: Some(Cow::Borrowed(&summary)),
            ..call("compactor", 1)
        },
        ObservedCall {
            thread: Some(observation("codex:main", None)),
            tip: Some("handoff"),
            length: 1,
            ..call("resume", 2)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    assert_eq!(graph.tips().collect::<Vec<_>>(), ["resume"]);
    let branch = graph.branch("resume").unwrap();
    assert_eq!(
        branch.calls.iter().map(|call| call.id).collect::<Vec<_>>(),
        ["compactor", "resume"]
    );
    assert_eq!(
        branch.calls[1].compaction.unwrap().source,
        Some(Locator::Reply {
            call: "compactor".into(),
            block: Some(2),
        })
    );
}

#[test]
fn tool_only_codex_compaction_uses_the_latest_text_in_the_same_turn() {
    let tool = Message::new(Role::Assistant, [Block::tool_call("id", "exec", "{}")]);
    let progress = Message::new(
        Role::Assistant,
        [
            Block::Reasoning(mpx_model::ReasoningBlock::omitted()),
            Block::text("Latest"),
            Block::tool_call("previous", "exec", "{}"),
        ],
    );
    let handoff = |text: &str| node(None, Message::user(format!("{CODEX_SUMMARY}\n{text}")));
    let nodes = BTreeMap::from([
        ("old", node(None, Message::assistant("Earlier"))),
        ("progress", node(Some("old"), progress)),
        ("tool", node(Some("progress"), tool.clone())),
        ("compact", node(Some("tool"), Message::user("Summarize"))),
        ("handoff", handoff("Latest")),
        ("stale", handoff("Earlier")),
    ]);
    let turn = crate::CallLinks::builder().turn_id("turn").build();
    let other = crate::CallLinks::builder().turn_id("other").build();
    let source = Locator::Input {
        call: "compactor".into(),
        message: 1,
        block: Some(1),
    };
    for (tip, links, thread, expected) in [
        ("handoff", &turn, "codex:main", Some(source)),
        ("stale", &turn, "codex:main", None),
        ("handoff", &other, "codex:main", None),
        ("handoff", &turn, "codex:worker", None),
    ] {
        let calls = [
            ObservedCall {
                kind: CallKind::Compaction,
                thread: Some(observation("codex:main", None)),
                links: &turn,
                tip: Some("compact"),
                length: 4,
                reply: Some(Cow::Borrowed(&tool)),
                ..call("compactor", 1)
            },
            ObservedCall {
                thread: Some(observation(thread, None)),
                links,
                tip: Some(tip),
                length: 1,
                ..call("resume", 2)
            },
        ];
        let graph = resolve("session", &calls, &nodes).unwrap();
        let branch = graph.branch("resume").unwrap();
        let compact = branch.calls.last().unwrap().compaction.unwrap();
        assert_eq!(compact.source, expected, "{tip} in {thread}");
        assert_eq!(branch.calls.len(), if expected.is_some() { 2 } else { 1 });
    }
}

fn claude_summary(body: &str) -> Message {
    let prefix = concat!(
        "This session is being continued from a previous conversation that ran out of context. ",
        "The summary below covers the earlier portion of the conversation."
    );
    Message::user(format!("{prefix}\n{body}"))
}

#[test]
fn initial_handoffs_follow_instructions_and_respect_the_client_format() {
    let antigravity = Message::user("<CONTEXT_SUMMARY>Progress</CONTEXT_SUMMARY>");
    let claude = claude_summary("Progress");
    let nodes = BTreeMap::from([
        ("policy", node(None, Message::system("policy"))),
        ("antigravity", node(Some("policy"), antigravity.clone())),
        ("claude", node(Some("policy"), claude.clone())),
        (
            "quoted",
            node(
                Some("claude"),
                Message::user(format!("{CODEX_SUMMARY}\nQuoted format")),
            ),
        ),
        ("user", node(Some("policy"), Message::user("new turn"))),
        ("late-claude", node(Some("user"), claude)),
        ("late-antigravity", node(Some("user"), antigravity)),
    ]);
    let calls = [
        ("codex", "antigravity", 2, Some("codex:main"), None),
        ("unidentified", "antigravity", 2, None, None),
        (
            "claude",
            "quoted",
            3,
            Some("claude:worker"),
            Some("Codex-TUI/fixture"),
        ),
        ("late-claude", "late-claude", 3, None, None),
        ("late-antigravity", "late-antigravity", 3, None, None),
    ]
    .map(|(id, tip, length, thread, user_agent)| ObservedCall {
        tip: Some(tip),
        length,
        thread: thread.map(|id| observation(id, None)),
        user_agent,
        ..call(id, 1)
    });
    let graph = resolve("session", &calls, &nodes).unwrap();
    for id in ["claude", "unidentified"] {
        let context = graph.branch(id).unwrap().calls[0].compaction.unwrap();
        assert_eq!(context.marker, marker_at(id, 1));
    }
    for id in ["codex", "late-claude", "late-antigravity"] {
        assert!(
            graph.branch(id).unwrap().calls[0].compaction.is_none(),
            "{id}"
        );
    }
}

#[test]
fn codex_compaction_follows_retained_context_and_has_a_detached_fallback() {
    let mut reply = Message::text(Role::Assistant, "Fixture summary");
    reply
        .content
        .insert(0, Block::Reasoning(mpx_model::ReasoningBlock::omitted()));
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
                entry.compaction.map(|context| &context.marker)
            ))
            .collect::<Vec<_>>(),
        [
            ("summarizer", 0, None),
            ("resume", 0, Some(&marker_at("resume", 2))),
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
fn claude_compaction_requires_a_complete_summary_in_a_compatible_thread() {
    let retained = Message::assistant("Reply retained across the reset");
    let nodes = BTreeMap::from([
        ("before", node(None, Message::user("Start"))),
        (
            "prompt",
            node(Some("before"), Message::user("Summarize progress")),
        ),
        (
            "summary",
            node(None, claude_summary("\nFixture summary\n\nClient footer.")),
        ),
        ("retained", node(Some("summary"), retained.clone())),
        ("next", node(Some("retained"), Message::user("Resume"))),
        (
            "partial",
            node(
                None,
                claude_summary("Earlier Fixture summary with more detail"),
            ),
        ),
    ]);
    let calls = [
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
            reply: Some(Cow::Owned(Message::assistant(
                "<analysis>Draft</analysis>\n<summary>\nFixture summary\n</summary>",
            ))),
            thread: Some(observation("main", None)),
            kind: CallKind::Compaction,
            agent: Some("claude"),
            ..call("summarizer", 2)
        },
        ObservedCall {
            tip: Some("next"),
            length: 3,
            ..call("resume", 3)
        },
        ObservedCall {
            tip: Some("next"),
            length: 3,
            thread: Some(observation("worker", None)),
            ..call("worker", 4)
        },
        ObservedCall {
            tip: Some("partial"),
            length: 1,
            user_agent: Some("claude-cli/1.0"),
            ..call("partial", 5)
        },
    ];
    let graph = resolve("session", &calls, &nodes).unwrap();
    let linked = graph.branch("resume").unwrap();
    assert_eq!(linked.calls[0].id, "summarizer");
    assert_eq!(graph.thread_for_call("resume").unwrap().id, "main");
    assert_eq!(
        linked.calls[1].compaction,
        Some(&Compaction {
            marker: marker_at("resume", 0),
            context_end: 1,
            source: Some(reply_at("summarizer", 0)),
        })
    );
    assert_eq!(graph.thread_for_call("worker").unwrap().id, "worker");
    for id in ["worker", "partial"] {
        let branch = graph.branch(id).unwrap();
        assert_eq!(detached_start(&branch), Some(id));
        assert!(branch.calls[0].compaction.unwrap().source.is_none());
    }
}

fn bash(args: &str) -> Message {
    Message::builder()
        .role(Role::Assistant)
        .content(vec![Block::tool_call(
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
