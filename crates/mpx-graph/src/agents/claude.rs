use mpx_model::{Block, Message, Role};
use serde::Deserialize;
use serde_json::Value;

use crate::{CallKind, ThreadMetadata};

use super::builtin::{Capture, Prompt, RequestMetadata, Summary, summary_body, unwrapped};

const SESSION_ID: &str = "x-claude-code-session-id";
const AGENT_ID: &str = "x-claude-code-agent-id";
const REQUEST_CLASS: &str = "x-claude-code-request-class";
const SUMMARY_PREFIX: &str = concat!(
    "This session is being continued from a previous conversation that ran out of context. ",
    "The summary below covers the earlier portion of the conversation."
);
const SUMMARY_PROMPT: &str = "Your task is to create a detailed summary of the conversation so far";

fn request_kind(request: Capture<'_>) -> Option<CallKind> {
    // Request class rejects even identical duplicates.
    match super::unique(request.values(REQUEST_CLASS))? {
        "main" | "subagent" | "workflow" => Some(CallKind::Turn),
        "compaction" => Some(CallKind::Compaction),
        "auxiliary" => Some(CallKind::Auxiliary),
        _ => None,
    }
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
            id.to_owned(),
            launch.skill_name.filter(|name| !name.trim().is_empty()),
        )
    })
}

/// Claude can omit a redundant `cd` when replaying a Bash invocation.
#[derive(Clone, Copy)]
pub(crate) struct ReplayContext<'a> {
    directory: &'a str,
}

impl<'a> ReplayContext<'a> {
    pub(crate) fn from_message(message: &'a Message) -> Option<Self> {
        if !message.role.is(Role::System) {
            return None;
        }
        message.content.iter().find_map(|block| {
            let Block::Text(part) = block else {
                return None;
            };
            let text = part.text();
            text.lines().find_map(|line| {
                let directory = line.trim().strip_prefix("- Primary working directory: ")?;
                (directory.starts_with('/')
                    && directory
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b)))
                .then_some(Self { directory })
            })
        })
    }

    pub(crate) fn for_agent(self, namespace: &str) -> Option<Self> {
        use super::Agent;
        (namespace == Claude.namespace()).then_some(self)
    }

    pub(crate) fn rewrite(self, name: &str, arguments: &Value) -> Option<Value> {
        if name != "Bash" {
            return None;
        }
        let elided = arguments
            .get("command")?
            .as_str()?
            .strip_prefix("cd ")?
            .strip_prefix(self.directory)?
            .strip_prefix(" && ")
            .filter(|body| !body.is_empty())?;
        let mut candidate = arguments.clone();
        candidate["command"] = Value::String(elided.to_owned());
        Some(candidate)
    }
}

pub(super) struct Claude;

impl super::Agent for Claude {
    fn namespace(&self) -> &'static str {
        "claude"
    }

    fn products(&self) -> &'static [&'static str] {
        &["claude-cli"]
    }

    fn request_metadata(&self, request: Capture<'_>) -> RequestMetadata {
        let thread = if request.header(SESSION_ID) == Some(request.session) {
            request.header(AGENT_ID).map(ThreadMetadata::new)
        } else {
            None
        };
        let kind = request_kind(request);
        RequestMetadata {
            client_request_id: request.header("x-client-request-id").map(str::to_owned),
            kind,
            thread,
            ..RequestMetadata::default()
        }
    }

    fn infer_kind(&self, prompt: Prompt<'_>) -> Option<CallKind> {
        let prompt = prompt.user?;
        (prompt.starts_with(SUMMARY_PROMPT)
            || (prompt.starts_with("CRITICAL: Respond with TEXT ONLY.")
                && prompt.contains(SUMMARY_PROMPT)))
        .then_some(CallKind::Compaction)
    }

    fn resumed_history<'a>(&self, text: &'a str, initial: bool) -> Option<&'a str> {
        initial
            .then(|| summary_body(text, SUMMARY_PREFIX))
            .flatten()
    }

    fn summary<'a>(&self, reply: &'a str) -> Option<Summary<'a>> {
        let summary = if reply.starts_with("<analysis>") {
            reply.split_once("</analysis>")?.1.trim_start()
        } else {
            reply
        };
        unwrapped(summary, "<summary>", "</summary>").map(Summary::LineBlock)
    }

    fn interpret_event<'a>(&self, event: &'a crate::Event) -> super::Telemetry<'a> {
        use super::telemetry::attr_text;
        let name = event.name.as_deref().unwrap_or_default();
        let attrs = &event.attributes;
        super::Telemetry {
            kind: telemetry_kind(name),
            turn: attr_text(attrs, "prompt.id"),
            tool: attr_text(attrs, "tool_use_id"),
            client_request: attr_text(attrs, "client_request_id"),
            failed: matches!(name, "claude_code.api_error" | "api_error"),
            response: None,
        }
    }
}

fn telemetry_kind(name: &str) -> Option<super::telemetry::TelemetryKind> {
    use super::telemetry::TelemetryKind::{Context, Decision, Inference, Tool, Turn};
    let short = name.strip_prefix("claude_code.").unwrap_or(name);
    Some(match short {
        "interaction" => Turn,
        "llm_request" | "api_request" | "api_error" => Inference,
        "tool.execution" | "tool_result" => Tool,
        "tool_decision" => Decision,
        "tool" | "user_prompt" => Context,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_classes_require_a_single_supported_value() {
        let classify = |headers: &[(&str, &str)]| {
            request_kind(Capture {
                session: "session",
                headers,
                request: None,
            })
        };
        let header = "x-claude-code-request-class";
        for (value, kind) in [
            ("main", CallKind::Turn),
            ("subagent", CallKind::Turn),
            ("workflow", CallKind::Turn),
            ("compaction", CallKind::Compaction),
            ("auxiliary", CallKind::Auxiliary),
        ] {
            assert_eq!(classify(&[(header, value)]), Some(kind));
        }
        for value in ["future", " auxiliary", "main,auxiliary", ""] {
            assert_eq!(classify(&[(header, value)]), None);
        }
        assert_eq!(classify(&[(header, "auxiliary"); 2]), None);
        assert_eq!(classify(&[]), None);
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
