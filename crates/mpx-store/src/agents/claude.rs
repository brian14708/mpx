use serde::Deserialize;

use crate::{ConversationKey, HttpHeader};

use super::{Thread, header};

pub(super) const SESSION_ID: &str = "x-claude-code-session-id";
pub(super) const AGENT_ID: &str = "x-claude-code-agent-id";

pub(super) fn thread(key: &ConversationKey, headers: &[HttpHeader]) -> Option<Thread> {
    if header(headers, SESSION_ID)? != key.conversation {
        return None;
    }
    Some(Thread {
        id: agent_id(header(headers, AGENT_ID)?),
        label: None,
        parent: None,
        main_candidate: None,
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ForkedSkill<'a> {
    agent_id: &'a str,
    skill_name: Option<String>,
}

pub(super) fn client_launch(text: &str) -> Option<(String, Option<String>)> {
    let (_, launch) = text
        .trim()
        .strip_prefix("<local-command-stdout>")?
        .split_once("</local-command-stdout>")?;
    let payload = launch
        .trim_start()
        .strip_prefix("<forked-skill-launch>")?
        .strip_suffix("</forked-skill-launch>")?;
    let launch: ForkedSkill<'_> = serde_json::from_str(payload).ok()?;
    let id = launch.agent_id.trim();
    (!id.is_empty()).then(|| {
        (
            agent_id(id),
            launch.skill_name.filter(|name| !name.trim().is_empty()),
        )
    })
}

fn agent_id(id: &str) -> String {
    format!("claude:{id}")
}
