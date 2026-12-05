use serde::Deserialize;

use crate::{ConversationKey, HttpHeader};

use super::{Thread, header};

pub(super) const TURN_METADATA: &str = "x-codex-turn-metadata";
pub(super) const PARENT_THREAD: &str = "x-codex-parent-thread-id";

#[derive(Deserialize)]
struct TurnMetadata {
    thread_id: String,
    thread_source: ThreadSource,
    agent_name: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ThreadSource {
    User,
    Subagent,
}

pub(super) fn thread(key: &ConversationKey, headers: &[HttpHeader]) -> Option<Thread> {
    let metadata: TurnMetadata = serde_json::from_str(header(headers, TURN_METADATA)?).ok()?;
    if metadata.thread_id.is_empty() {
        return None;
    }
    let (parent, main_candidate) = match metadata.thread_source {
        ThreadSource::User => (None, Some(metadata.thread_id == key.conversation)),
        ThreadSource::Subagent => (header(headers, PARENT_THREAD).map(agent_id), None),
    };
    Some(Thread {
        id: agent_id(&metadata.thread_id),
        label: metadata.agent_name.filter(|name| !name.trim().is_empty()),
        parent,
        main_candidate,
    })
}

fn agent_id(thread_id: &str) -> String {
    format!("codex:{thread_id}")
}
