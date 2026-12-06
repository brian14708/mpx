use serde::Deserialize;

use crate::{CallKind, ThreadMetadata, classifier::Classification};

use super::builtin::{header, summary_body};

const TURN_METADATA: &str = "x-codex-turn-metadata";
const PARENT_THREAD: &str = "x-codex-parent-thread-id";
const SUMMARY_PREFIX: &str = concat!(
    "Another language model started to solve this problem and produced a summary of its thinking process. ",
    "You also have access to the state of the tools that were used by that language model. ",
    "Use this to build on the work that has already been done and avoid duplicating work. ",
    "Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:"
);

#[derive(Deserialize)]
struct TurnMetadata {
    thread_id: Option<String>,
    thread_source: ThreadSource,
    agent_name: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ThreadSource {
    User,
    Subagent,
    ThreadTitle,
    /// A source added by a newer client; keep the thread identity it reports.
    #[serde(other)]
    Unknown,
}

pub(super) fn observe_headers(
    session_id: &str,
    headers: &[(&str, &str)],
) -> Option<Classification> {
    let metadata: TurnMetadata =
        serde_json::from_str(header(headers.iter().copied(), TURN_METADATA)?).ok()?;
    let thread_id = metadata
        .thread_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    let (parent_thread_id, user_thread_matches_session) = match metadata.thread_source {
        ThreadSource::User => (None, Some(thread_id? == session_id)),
        ThreadSource::Subagent | ThreadSource::Unknown => (
            header(headers.iter().copied(), PARENT_THREAD).map(str::to_owned),
            None,
        ),
        ThreadSource::ThreadTitle => {
            return Some(Classification {
                kind: Some(CallKind::Auxiliary),
                ..Classification::default()
            });
        }
    };
    Some(Classification {
        thread: Some(ThreadMetadata {
            id: thread_id?.to_owned(),
            label: metadata.agent_name.filter(|name| !name.trim().is_empty()),
            parent_thread_id,
            user_thread_matches_session,
        }),
        ..Classification::default()
    })
}

pub(super) fn matches_user_agent(product: &str) -> bool {
    ["codex-tui", "codex_cli_rs", "codex-cli"]
        .iter()
        .any(|name| product.eq_ignore_ascii_case(name))
}

pub(super) fn replacement_summary(text: &str) -> Option<&str> {
    summary_body(text, SUMMARY_PREFIX)
}

pub(super) fn is_summary_prompt(prompt: &str) -> bool {
    prompt.starts_with("You are performing a CONTEXT CHECKPOINT COMPACTION.")
}
