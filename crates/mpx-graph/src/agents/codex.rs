use std::collections::BTreeMap;

use mpx_protocol::{ContentBlock, Message};
use serde::Deserialize;

use crate::{CallKind, THREAD_NAME_LABEL, ThreadMetadata, ThreadRole, classifier::Classification};

use super::builtin::{header, summary_body};

const TURN_METADATA: &str = "x-codex-turn-metadata";
const PARENT_THREAD: &str = "x-codex-parent-thread-id";
const SUBAGENT: &str = "x-openai-subagent";
const INHERITED_HISTORY: &str = "You are now a newly spawned child agent. The preceding conversation is inherited parent context.";
const SUMMARY_PREFIX: &str = concat!(
    "Another language model started to solve this problem and produced a summary of its thinking process. ",
    "You also have access to the state of the tools that were used by that language model. ",
    "Use this to build on the work that has already been done and avoid duplicating work. ",
    "Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:"
);

#[derive(Deserialize)]
struct TurnMetadata {
    thread_id: Option<String>,
    thread_source: Option<String>,
    parent_thread_id: Option<String>,
    agent_name: Option<String>,
    agent_nickname: Option<String>,
    agent_path: Option<String>,
    subagent_kind: Option<String>,
}

pub(super) fn observe_headers(session_id: &str, headers: &[(&str, &str)]) -> Classification {
    let Some(raw) = header(headers.iter().copied(), TURN_METADATA) else {
        return Classification::default();
    };
    let Ok(metadata) = serde_json::from_str::<TurnMetadata>(raw) else {
        return Classification::default();
    };
    let thread_id = metadata
        .thread_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    let source = metadata.thread_source.as_deref().unwrap_or_default().trim();
    let kind = header(headers.iter().copied(), SUBAGENT)
        .or(metadata.subagent_kind.as_deref())
        .map(str::trim)
        .filter(|kind| !kind.is_empty());
    let spawned = kind.is_some_and(is_spawned);
    if !spawned && (source != "user" || kind.is_some()) {
        return Classification {
            kind: Some(CallKind::Auxiliary),
            ..Classification::default()
        };
    }
    let nickname = clean(metadata.agent_nickname);
    let agent_name = clean(metadata.agent_name);
    let agent_path = clean(metadata.agent_path);
    let label = nickname
        .clone()
        .or_else(|| agent_name.clone())
        .or_else(|| agent_path.clone());
    let mut labels = BTreeMap::new();
    if !source.is_empty() {
        labels.insert("source".to_owned(), source.to_owned());
    }
    if let Some(kind) = kind {
        labels.insert("kind".to_owned(), kind.to_owned());
    }
    for (key, value) in [
        ("nickname", nickname),
        ("agent_name", agent_name),
        ("agent_path", agent_path),
    ] {
        if let Some(value) = value {
            labels.insert(key.to_owned(), value);
        }
    }
    let Some(id) = thread_id.map(str::to_owned) else {
        return Classification::default();
    };
    let matches_session = id == session_id;
    let thread = if spawned {
        let parent = metadata
            .parent_thread_id
            .or_else(|| header(headers.iter().copied(), PARENT_THREAD).map(str::to_owned));
        ThreadMetadata {
            role: parent.map_or(ThreadRole::Unspecified, |parent| ThreadRole::Delegated {
                parent,
            }),
            labels: with_name(labels, Some(subagent_label(label))),
            ..ThreadMetadata::new(id)
        }
    } else {
        ThreadMetadata {
            role: ThreadRole::User { matches_session },
            labels: with_name(labels, label),
            ..ThreadMetadata::new(id)
        }
    };
    Classification {
        thread: Some(thread),
        ..Classification::default()
    }
}

fn is_spawned(kind: &str) -> bool {
    matches!(kind, "collab_spawn" | "thread_spawn")
}

fn clean(value: Option<String>) -> Option<String> {
    let value = value?;
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn with_name(
    mut labels: BTreeMap<String, String>,
    name: Option<String>,
) -> BTreeMap<String, String> {
    if let Some(name) = name {
        labels.insert(THREAD_NAME_LABEL.to_owned(), name);
    }
    labels
}

fn subagent_label(label: Option<String>) -> String {
    label
        .filter(|label| label != "/root")
        .unwrap_or_else(|| "Subagent".to_owned())
}

pub(super) fn inherited_history_start(message: &Message) -> bool {
    message.content.iter().any(|block| {
        let ContentBlock::Text { text, .. } = block else {
            return false;
        };
        text.trim_start().starts_with(INHERITED_HISTORY)
    })
}

pub(super) fn matches_user_agent(product: &str) -> bool {
    ["codex-tui", "codex_cli_rs", "codex-cli"]
        .iter()
        .any(|name| product.eq_ignore_ascii_case(name))
}

#[derive(Deserialize)]
struct ExecResult<'a> {
    #[serde(rename = "chunk_id")]
    _chunk_id: &'a str,
    #[serde(rename = "wall_time_seconds")]
    _wall_time_seconds: f64,
    #[serde(rename = "output")]
    _output: serde::de::IgnoredAny,
    exit_code: i32,
}

pub(crate) fn command_failed(tool: &str, content: &[ContentBlock]) -> bool {
    content.iter().any(|block| {
        let ContentBlock::Text { text, .. } = block else {
            return false;
        };
        match tool {
            "exec" | "wait" => serde_json::from_str::<ExecResult<'_>>(text)
                .is_ok_and(|result| result.exit_code != 0),
            "exec_command" | "write_stdin" => {
                exec_output_exit_code(text).is_some_and(|code| code != 0)
            }
            _ => false,
        }
    })
}

fn exec_output_exit_code(text: &str) -> Option<i32> {
    // Read the harness header before the command's own output.
    let mut header = text.lines().skip_while(|line| {
        line.is_empty()
            || line.starts_with("Warning: truncated output (original token count: ")
            || line.starts_with("Total output lines: ")
            || line.starts_with("Chunk ID: ")
    });
    header
        .next()?
        .strip_prefix("Wall time: ")?
        .strip_suffix(" seconds")?;
    header
        .next()?
        .strip_prefix("Process exited with code ")?
        .parse()
        .ok()
}

pub(super) fn replacement_summary(text: &str) -> Option<&str> {
    summary_body(text, SUMMARY_PREFIX)
}

pub(super) fn is_summary_prompt(prompt: &str) -> bool {
    prompt.starts_with("You are performing a CONTEXT CHECKPOINT COMPACTION.")
}
