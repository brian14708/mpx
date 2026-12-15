//! Context replacement in the public thread view.

use mpx_graph::{
    CallOutcome, CallRecord, MessageGraph, Result, Step, StepPart, StepSource, Thread,
    ThreadMetadata,
};
use mpx_model::{
    ApiError, ApiErrorKind, Block, EnumToken, Extensions, Message, ModelRequest, ModelResponse,
    Protocol, Role, ToolOutput,
};
use serde_json::json;

fn call(
    id: &str,
    sequence: u64,
    input: impl Into<Vec<Message>>,
    output: impl Into<Vec<Block>>,
) -> CallRecord {
    CallRecord::builder()
        .id(id)
        .sequence(sequence)
        .request(ModelRequest::new("test", input))
        .outcome(CallOutcome::complete(
            ModelResponse::builder().id(id).content(output).build(),
        ))
        .build()
}

fn failed(id: &str, sequence: u64, input: impl Into<Vec<Message>>) -> CallRecord {
    let mut record = call(id, sequence, input, []);
    record.outcome = CallOutcome::Error {
        error: ApiError::new(ApiErrorKind::BadResponse, "unavailable"),
    };
    record
}

fn checkpoint(id: &str) -> Block {
    Block::native(
        Protocol::Responses,
        json!({"type":"compaction","id":id,"encrypted_content":"opaque"}),
        vec![],
    )
}

fn marker(id: &str) -> Message {
    Message::new(Role::Assistant, [checkpoint(id)])
}

fn replays(steps: &[Step]) -> Vec<&[usize]> {
    steps
        .iter()
        .filter_map(|step| Some(step.compaction.as_ref()?.replayed_step_ids.as_slice()))
        .collect()
}

#[test]
fn successful_retries_cover_failures_across_context_resets() -> Result<()> {
    let first = [Message::user("question")];
    let second = [marker("a"), Message::user("continue")];
    let mut calls = [
        failed("failed", 1, first.clone()),
        call("retry", 2, first, [checkpoint("a")]),
        failed("failed-again", 3, second.clone()),
        call("retry-again", 4, second, [checkpoint("b")]),
        failed("other", 5, [marker("a"), Message::user("different")]),
        call("resumed", 6, [marker("b")], [Block::text("ready")]),
        call(
            "last",
            7,
            [
                marker("b"),
                Message::assistant("ready"),
                Message::user("go"),
            ],
            [Block::text("done")],
        ),
    ];
    for record in &mut calls {
        record.thread = Some(ThreadMetadata::new("main"));
    }
    let graph = MessageGraph::from_calls("session", calls)?;
    assert_eq!(
        graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
        ["last", "other"]
    );
    let resumed = graph.thread("resumed").unwrap();
    assert_eq!(
        resumed.messages(),
        [&marker("b"), &Message::assistant("ready")]
    );
    assert_eq!(resumed.tips().len(), 2);
    assert_eq!(graph.thread("failed-again").unwrap().root().id(), "retry");
    Ok(())
}

#[test]
fn a_shared_input_prefix_in_a_later_window_does_not_cover_a_distinct_failure() -> Result<()> {
    let shared = Message::user("shared");
    let mut calls = [
        failed("failed", 1, [shared.clone()]),
        call("first", 2, [Message::user("different")], [checkpoint("a")]),
        call("resumed", 3, [shared, marker("a")], [Block::text("done")]),
    ];
    for record in &mut calls {
        record.thread = Some(ThreadMetadata::new("main"));
    }
    let graph = MessageGraph::from_calls("session", calls)?;
    assert_eq!(
        graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
        ["resumed", "failed"]
    );
    Ok(())
}

#[test]
fn a_replacement_prompt_does_not_cover_the_same_prompt_in_a_continuation() -> Result<()> {
    let mut append = failed("append", 2, [Message::user("again")]);
    append.request.previous_response_id = Some("first".into());
    let graph = MessageGraph::from_calls(
        "session",
        [
            call("first", 1, [Message::user("question")], [checkpoint("a")]),
            append,
            call("reset", 3, [Message::user("again"), marker("a")], []),
        ],
    )?;
    assert_eq!(
        graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
        ["reset", "append"]
    );
    Ok(())
}

#[test]
fn retries_must_share_the_same_external_parent() -> Result<()> {
    let prompt = [Message::user("next")];
    let mut calls = [
        failed("unrelated", 1, prompt.clone()),
        failed("retried", 2, prompt.clone()),
        call("success", 3, prompt, [Block::text("done")]),
    ];
    for (record, id) in calls.iter_mut().zip(["other", "prior", "prior"]) {
        record.thread = Some(ThreadMetadata::new("main"));
        record.request.previous_response_id = Some(id.into());
    }
    let graph = MessageGraph::from_calls("session", calls)?;
    assert_eq!(
        graph.tips().map(Thread::tip_id).collect::<Vec<_>>(),
        ["success", "unrelated"]
    );
    Ok(())
}

#[test]
fn identical_user_turns_are_reused_once_each_only_inside_the_replacement() -> Result<()> {
    let again = || Message::user("again");
    let graph = MessageGraph::from_calls(
        "session",
        [
            call("start", 1, [again()], [Block::text("ok")]),
            call(
                "repeat",
                2,
                [again(), Message::assistant("ok"), again()],
                [checkpoint("a")],
            ),
            // Two earlier occurrences, one extra inside the replacement.
            call(
                "resume",
                3,
                [again(), again(), again(), marker("a")],
                [checkpoint("b")],
            ),
            // An unused match remains, but the last prompt follows the checkpoint.
            call("last", 4, [again(), again(), marker("b"), again()], []),
        ],
    )?;
    let steps = graph.thread("last").unwrap().steps();
    assert_eq!(replays(&steps), [&[1, 3], &[1, 3]]);
    let users: Vec<_> = steps
        .iter()
        .filter(|s| s.source == StepSource::User)
        .map(|s| s.step_id)
        .collect();
    assert_eq!(users, [1, 3, 6, 9]);
    Ok(())
}

#[test]
fn reordered_prompts_and_bundled_instructions_link_to_the_original_steps() -> Result<()> {
    let policy = Message::new(
        Role::System,
        [Block::text("rules"), Block::text("settings")],
    );
    let mut bundled = policy.clone();
    bundled.content.insert(0, Block::text("running"));
    bundled.extensions = Extensions::from_wire_fields(Protocol::Responses, [("id", "fresh-id")]);
    let mut first = call(
        "first",
        1,
        [policy.clone(), Message::user("question")],
        [checkpoint("a")],
    );
    first.links.turn_id = Some("original".into());
    let mut second = call(
        "second",
        2,
        [Message::user("question"), bundled, marker("a")],
        [checkpoint("b")],
    );
    second.links.turn_id = Some("continued".into());
    let last = call(
        "last",
        3,
        [policy, Message::user("question"), marker("b")],
        [],
    );
    let graph = MessageGraph::from_calls("session", [first, second, last.clone()])?;
    let thread = graph.thread("last").unwrap();
    let steps = thread.steps();
    assert_eq!(replays(&steps), [&[2, 1], &[1, 2]]);
    assert_eq!(steps[4].content, [StepPart::Block(Block::text("running"))]);
    assert!(
        !thread.turns()[1]
            .steps()
            .iter()
            .any(|s| s.source == StepSource::User)
    );
    assert_eq!(thread.tip().to_record(), last);
    Ok(())
}

#[test]
fn changed_prompts_and_opaque_events_remain_visible() -> Result<()> {
    let developer = EnumToken::with_text(Role::System, "developer");
    let event = Message::new(
        Role::User,
        [Block::native(
            Protocol::Responses,
            json!({"type":"agent_message","content":"continue"}),
            vec![],
        )],
    );
    let instruction = Message::request_instruction([Block::text("request only")]);
    let ordered = |a, b| {
        Message::new(
            Role::User,
            [Block::text("shared"), Block::text(a), Block::text(b)],
        )
    };
    let old = [
        Message::user("unchanged"),
        Message::text(developer, "policy"),
        ordered("a", "b"),
        Message::user("new"),
        Message::user("suffix"),
        event.clone(),
        instruction,
    ];
    let new = [
        Message::user("unchanged"),
        Message::system("policy"),
        ordered("b", "a"),
        Message::new(Role::User, [Block::text("new"), Block::text("suffix")]),
        event,
        Message::system("request only"),
        marker("a"),
    ];
    let graph = MessageGraph::from_calls(
        "session",
        [
            call("first", 1, old, [checkpoint("a")]),
            call("resume", 2, new, []),
        ],
    )?;
    let steps = graph.thread("resume").unwrap().steps();
    assert_eq!(replays(&steps), [&[1]]);
    Ok(())
}

#[test]
fn a_provider_summary_without_an_id_needs_one_source_in_the_thread() -> Result<()> {
    let item = Block::native(
        Protocol::Messages,
        json!({"type":"compaction", "content":"Progress"}),
        vec![],
    );
    let source = |id, sequence, thread: &str| {
        let mut record = call(id, sequence, [Message::user("old")], [item.clone()]);
        record.thread = Some(ThreadMetadata::new(thread));
        record
    };
    let mut resume = call(
        "resume",
        4,
        [Message::new(Role::Assistant, [item.clone()])],
        [],
    );
    resume.thread = Some(ThreadMetadata::new("main"));
    let mut graph = MessageGraph::from_calls(
        "session",
        [
            source("original", 1, "main"),
            source("worker", 2, "other"),
            resume,
        ],
    )?;
    assert_eq!(graph.thread("resume").unwrap().root().id(), "original");
    graph.push_call(source("duplicate", 3, "main"))?;
    assert_eq!(graph.thread("resume").unwrap().root().id(), "resume");
    Ok(())
}

#[test]
fn only_a_context_reset_separates_tool_results_from_earlier_calls() -> Result<()> {
    let before = call(
        "before",
        1,
        [Message::user("question")],
        [Block::tool_call("tool", "lookup", "{}"), checkpoint("a")],
    );
    let input = [
        Message::user("question"),
        Message::new(Role::Assistant, [Block::text("retained"), checkpoint("a")]),
        Message::new(
            Role::Tool,
            [Block::tool_result("tool", ToolOutput::text("found"))],
        ),
    ];
    let reset = call("reset", 2, input.clone(), []);
    let mut append = call("append", 3, input, []);
    append.request.previous_response_id = Some("before".into());
    let graph = MessageGraph::from_calls("session", [before, reset, append])?;

    let reset = graph.thread("reset").unwrap().steps();
    assert_eq!(replays(&reset), [&[1]]);
    assert_eq!(reset[3].content, [StepPart::Block(Block::text("retained"))]);
    let old = &reset[1].actions[0];
    let new = &reset[4].actions[0];
    assert_eq!(old.result_locator, None);
    assert_ne!(old.action_id, new.action_id);
    assert_eq!(new.results, [ToolOutput::text("found")]);

    let append = graph.thread("append").unwrap().steps();
    assert_eq!(replays(&append), [&[] as &[usize]]);
    assert_eq!(append[1].actions[0].results, [ToolOutput::text("found")]);
    Ok(())
}
