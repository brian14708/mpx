use mpx_protocol::{ContentBlock, Message, Role};
use serde::Deserialize;
use serde_json::Value;

use crate::{CallKind, ThreadMetadata, classifier::Classification};

use super::builtin::{header, summary_body, unwrapped};

const SESSION_ID: &str = "x-claude-code-session-id";
const AGENT_ID: &str = "x-claude-code-agent-id";
const REQUEST_CLASS: &str = "x-claude-code-request-class";
const SUMMARY_PREFIX: &str = concat!(
    "This session is being continued from a previous conversation that ran out of context. ",
    "The summary below covers the earlier portion of the conversation."
);
const SUMMARY_PROMPT: &str = "Your task is to create a detailed summary of the conversation so far";

fn thread<'a>(
    session_id: &str,
    header: impl Fn(&str) -> Option<&'a str>,
) -> Option<ThreadMetadata> {
    if header(SESSION_ID)? != session_id {
        return None;
    }
    Some(ThreadMetadata::new(header(AGENT_ID)?))
}

fn request_kind<'a>(headers: impl Iterator<Item = (&'a str, &'a str)>) -> Option<CallKind> {
    match unique_header(headers, REQUEST_CLASS)? {
        "main" | "subagent" | "workflow" => Some(CallKind::Turn),
        "compaction" => Some(CallKind::Compaction),
        "auxiliary" => Some(CallKind::Auxiliary),
        _ => None,
    }
}

/// Unlike [`header`], rejects any repeated value: the request class must be unambiguous.
fn unique_header<'a>(
    headers: impl Iterator<Item = (&'a str, &'a str)>,
    name: &str,
) -> Option<&'a str> {
    let mut values = headers
        .filter(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value);
    let value = values.next()?;
    values.next().is_none().then_some(value)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ForkedSkill<'a> {
    agent_id: &'a str,
    skill_name: Option<String>,
}

pub(super) fn observe_headers(session_id: &str, headers: &[(&str, &str)]) -> Classification {
    let thread = thread(session_id, |name| header(headers.iter().copied(), name));
    let kind = request_kind(headers.iter().copied());
    Classification {
        kind,
        thread,
        ..Classification::default()
    }
}

pub(super) const fn matches_user_agent(product: &str) -> bool {
    product.eq_ignore_ascii_case("claude-cli")
}

pub(super) fn replacement_summary(text: &str, message_index: usize) -> Option<&str> {
    (message_index == 0)
        .then(|| summary_body(text, SUMMARY_PREFIX))
        .flatten()
}

pub(super) fn is_summary_prompt(prompt: &str) -> bool {
    prompt.starts_with(SUMMARY_PROMPT)
        || (prompt.starts_with("CRITICAL: Respond with TEXT ONLY.")
            && prompt.contains(SUMMARY_PROMPT))
}

pub(super) fn produced_summary(reply: &str) -> Option<&str> {
    let summary = if reply.starts_with("<analysis>") {
        reply.split_once("</analysis>")?.1.trim_start()
    } else {
        reply
    };
    unwrapped(summary, "<summary>", "</summary>")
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
            id.to_owned(),
            launch.skill_name.filter(|name| !name.trim().is_empty()),
        )
    })
}

pub(super) fn context(message: &Message) -> Option<&str> {
    if !message.role.is(Role::System) {
        return None;
    }
    message.content.iter().find_map(|block| {
        let ContentBlock::Text { text, .. } = block else {
            return None;
        };
        text.lines().find_map(|line| {
            let directory = line.trim().strip_prefix("- Primary working directory: ")?;
            (directory.starts_with('/')
                && directory
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b)))
            .then_some(directory)
        })
    })
}

pub(super) fn replay_candidate(name: &str, arguments: &Value, directory: &str) -> Option<Value> {
    if name != "Bash" {
        return None;
    }
    let elided = arguments
        .get("command")?
        .as_str()?
        .strip_prefix("cd ")?
        .strip_prefix(directory)?
        .strip_prefix(" && ")
        .filter(|body| !body.is_empty())?;
    let mut candidate = arguments.clone();
    candidate["command"] = Value::String(elided.to_owned());
    Some(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    pub(super) fn request_classes_require_a_single_supported_value() {
        let header = "x-claude-code-request-class";
        for (value, kind) in [
            ("main", CallKind::Turn),
            ("subagent", CallKind::Turn),
            ("workflow", CallKind::Turn),
            ("compaction", CallKind::Compaction),
            ("auxiliary", CallKind::Auxiliary),
        ] {
            assert_eq!(request_kind(std::iter::once((header, value))), Some(kind));
        }
        for value in ["future", " auxiliary", "main,auxiliary", ""] {
            assert_eq!(request_kind(std::iter::once((header, value))), None);
        }
        assert_eq!(request_kind([(header, "auxiliary"); 2].into_iter()), None);
        assert_eq!(request_kind(std::iter::empty()), None);
    }

    #[test]
    fn client_launch_parses_forked_skill_launch_tags() {
        let valid = concat!(
            "<local-command-stdout>Running in the background as @review</local-command-stdout>\n",
            r#"<forked-skill-launch>{"agentId":"worker-1","skillName":"review"}</forked-skill-launch>"#,
        );
        assert_eq!(
            client_launch(valid),
            Some(("worker-1".to_owned(), Some("review".to_owned())))
        );

        let no_skill = concat!(
            "<local-command-stdout>ok</local-command-stdout>",
            r#"<forked-skill-launch>{"agentId":" worker-2 ","skillName":"  "}</forked-skill-launch>"#,
        );
        assert_eq!(client_launch(no_skill), Some(("worker-2".to_owned(), None)));

        let blank_agent = concat!(
            "<local-command-stdout>ok</local-command-stdout>",
            r#"<forked-skill-launch>{"agentId":"  ","skillName":"review"}</forked-skill-launch>"#,
        );
        assert_eq!(client_launch(blank_agent), None);

        let wrapped = format!("<transcript>{valid}</transcript>");
        assert_eq!(client_launch(&wrapped), None);

        let invalid_json = "<local-command-stdout>ok</local-command-stdout><forked-skill-launch>{bad}</forked-skill-launch>";
        assert_eq!(client_launch(invalid_json), None);
    }
}
