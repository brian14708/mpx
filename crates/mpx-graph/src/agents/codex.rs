use std::collections::BTreeMap;

use mpx_model::{Block, Message, Protocol};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{CallKind, THREAD_NAME_LABEL, ThreadMetadata, ThreadRole};

use super::builtin::{Capture, Prompt, RequestMetadata, Summary, summary_body};

const TURN_METADATA: &str = "x-codex-turn-metadata";
const PARENT_THREAD: &str = "x-codex-parent-thread-id";
const SUBAGENT: &str = "x-openai-subagent";
const CLIENT_METADATA: &str = "client_metadata";
const THREAD_ID: &str = "thread_id";
const TURN_ID: &str = "turn_id";
const INHERITED_HISTORY: &str = "You are now a newly spawned child agent. The preceding conversation is inherited parent context.";
const SUMMARY_PREFIX: &str = concat!(
    "Another language model started to solve this problem and produced a summary of its thinking process. ",
    "You also have access to the state of the tools that were used by that language model. ",
    "Use this to build on the work that has already been done and avoid duplicating work. ",
    "Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:"
);

#[derive(Default, Deserialize)]
struct TurnMetadata {
    turn_id: Option<String>,
    thread_id: Option<String>,
    thread_source: Option<String>,
    parent_thread_id: Option<String>,
    agent_name: Option<String>,
    agent_nickname: Option<String>,
    agent_path: Option<String>,
    subagent_kind: Option<String>,
}

fn is_spawned(kind: &str) -> bool {
    matches!(kind, "collab_spawn" | "thread_spawn")
}

fn clean(value: Option<String>) -> Option<String> {
    let value = value?;
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn client_metadata(request: Capture<'_>) -> Option<&Map<String, Value>> {
    request
        .request?
        .extensions
        .wire(Protocol::Responses)?
        .get(CLIENT_METADATA)?
        .as_object()
}

fn client_text<'a>(metadata: Option<&'a Map<String, Value>>, key: &str) -> Option<&'a str> {
    metadata?
        .get(key)?
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn body_turn_metadata(metadata: &Map<String, Value>) -> Option<TurnMetadata> {
    match metadata.get(TURN_METADATA)? {
        Value::String(raw) => serde_json::from_str(raw).ok(),
        value @ Value::Object(_) => serde_json::from_value(value.clone()).ok(),
        _ => None,
    }
}

fn request_turn_metadata(
    request: Capture<'_>,
) -> Option<(TurnMetadata, Option<&Map<String, Value>>)> {
    // Direct headers are compatibility projections. Preserve their existing
    // precedence when present, and fall back to the canonical body metadata
    // when a proxy has stripped them.
    if request.values(TURN_METADATA).next().is_some() {
        let metadata = serde_json::from_str(request.header(TURN_METADATA)?).ok()?;
        return Some((metadata, None));
    }
    let client = client_metadata(request)?;
    let has_codex_fields = client.contains_key(TURN_METADATA)
        || client.contains_key("x-codex-installation-id")
        || client.contains_key("x-codex-window-id")
        || client.contains_key(SUBAGENT)
        || client.contains_key(PARENT_THREAD);
    if !has_codex_fields {
        return None;
    }
    let metadata = if client.contains_key(TURN_METADATA) {
        body_turn_metadata(client)?
    } else {
        TurnMetadata::default()
    };
    Some((metadata, Some(client)))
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

pub(crate) fn inherits_history(thread: &ThreadMetadata) -> bool {
    use super::Agent;
    matches!(thread.role, ThreadRole::Delegated { .. })
        && thread
            .id
            .split_once(':')
            .is_some_and(|(id, _)| id == Codex.namespace())
}

pub(crate) fn inherited_history_start(message: &Message) -> bool {
    message.content.iter().any(|block| {
        let Block::Text(part) = block else {
            return false;
        };
        let text = part.text();
        text.trim_start().starts_with(INHERITED_HISTORY)
    })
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

pub(super) fn command_failed(tool: &str, content: &[Block]) -> Option<bool> {
    content
        .iter()
        .filter_map(|block| {
            let Block::Text(part) = block else {
                return None;
            };
            let text = part.text();
            let code = match tool {
                "exec" | "wait" => serde_json::from_str::<ExecResult<'_>>(text).ok()?.exit_code,
                "exec_command" | "write_stdin" => exec_output_exit_code(text)?,
                _ => return None,
            };
            Some(code != 0)
        })
        .max()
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

pub(super) struct Codex;

impl super::Agent for Codex {
    fn namespace(&self) -> &'static str {
        "codex"
    }

    fn products(&self) -> &'static [&'static str] {
        &["codex-tui", "codex_cli_rs", "codex-cli"]
    }

    fn request_metadata(&self, request: Capture<'_>) -> RequestMetadata {
        let Some((metadata, client)) = request_turn_metadata(request) else {
            return RequestMetadata::default();
        };
        let thread_id =
            clean(metadata.thread_id).or_else(|| client_text(client, THREAD_ID).map(str::to_owned));
        let source = metadata
            .thread_source
            .as_deref()
            .map(str::trim)
            .filter(|source| !source.is_empty())
            .or_else(|| client_text(client, "thread_source"))
            .unwrap_or_default()
            .to_owned();
        let kind = request
            .header(SUBAGENT)
            .or_else(|| client_text(client, SUBAGENT))
            .or(metadata.subagent_kind.as_deref())
            .map(str::trim)
            .filter(|kind| !kind.is_empty());
        let spawned = kind.is_some_and(is_spawned);
        if !spawned && (source != "user" || kind.is_some()) {
            return RequestMetadata {
                kind: Some(CallKind::Auxiliary),
                ..RequestMetadata::default()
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
            labels.insert("source".to_owned(), source);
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
        let Some(id) = thread_id else {
            return RequestMetadata::default();
        };
        let matches_session = id == request.session;
        let thread = if spawned {
            let parent = metadata
                .parent_thread_id
                .or_else(|| request.header(PARENT_THREAD).map(str::to_owned))
                .or_else(|| client_text(client, PARENT_THREAD).map(str::to_owned));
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
        RequestMetadata {
            turn_id: clean(metadata.turn_id)
                .or_else(|| client_text(client, TURN_ID).map(str::to_owned)),
            thread: Some(thread),
            ..RequestMetadata::default()
        }
    }

    fn infer_kind(&self, prompt: Prompt<'_>) -> Option<CallKind> {
        let prompt = prompt.user?;
        (prompt.starts_with("You are performing a CONTEXT CHECKPOINT COMPACTION."))
            .then_some(CallKind::Compaction)
    }

    fn resumed_history<'a>(&self, text: &'a str, _initial: bool) -> Option<&'a str> {
        summary_body(text, SUMMARY_PREFIX)
    }

    fn summary<'a>(&self, reply: &'a str) -> Option<Summary<'a>> {
        Some(Summary::Exact(reply))
    }

    fn reuses_assistant_text(&self, reply: &Message) -> bool {
        // A tool-only compaction can leave the previous assistant message
        // as the last visible text available to Codex for its handoff.
        reply
            .content
            .iter()
            .any(|block| matches!(block, Block::ToolCall(_)))
            && reply
                .content
                .iter()
                .all(|block| matches!(block, Block::ToolCall(_) | Block::Reasoning(_)))
    }

    fn interpret_event<'a>(&self, event: &'a crate::Event) -> super::Telemetry<'a> {
        use super::telemetry::attr_text;
        let name = event.name.as_deref().unwrap_or_default();
        let attrs = &event.attributes;
        super::Telemetry {
            kind: telemetry_kind(name),
            turn: attr_text(attrs, "turn.id").or_else(|| attr_text(attrs, "turn_id")),
            tool: attr_text(attrs, "call_id"),
            response: attr_text(attrs, "gen_ai.response.id"),
            ..super::Telemetry::default()
        }
    }
}

fn telemetry_kind(name: &str) -> Option<super::telemetry::TelemetryKind> {
    use super::telemetry::TelemetryKind::{Context, Decision, Inference, Tool};
    Some(match name {
        "codex.api_request" | "codex.sse_event" | "codex.websocket_event" => Inference,
        "codex.tool_result" => Tool,
        "codex.tool_decision" => Decision,
        "turn/start" | "codex.turn_ttft" | "codex.user_prompt" => Context,
        _ => return None,
    })
}
