use std::{borrow::Cow, collections::HashMap};

use crate::{CallKind, Event, Signal};

use mpx_protocol::{ContentBlock, Message};

use super::builtin::{Prompt, Summary, system_text, unwrapped, user_text};

pub(super) fn main_thread_hint(text: &str) -> bool {
    text.trim_start().starts_with("<USER_REQUEST>")
}

pub(crate) fn replay_instructions(text: &str) -> Option<String> {
    // The client can add or remove workspace rules while replaying a history.
    let (before, rules) = text.split_once("\n</skills>\n<user_rules>\n")?;
    let (_, after) = rules.split_once("\n</user_rules>\n<cli_overrides>\n")?;
    Some(format!("{before}\n</skills>\n<cli_overrides>\n{after}"))
}

pub(super) fn wrapped_prompt(text: &str) -> Option<&str> {
    let text = text.trim();
    let body = text
        .strip_prefix("<SYSTEM_MESSAGE>")
        .or_else(|| text.split_once("\n<SYSTEM_MESSAGE>").map(|(_, body)| body))?;
    let (_, prompt) = body
        .strip_suffix("</SYSTEM_MESSAGE>")?
        .trim_start()
        .strip_prefix("[Message] ")?
        .split_once(" content=")?;
    let prompt = prompt.trim();
    (!prompt.is_empty()).then_some(prompt)
}

pub(super) fn launch_prompt<'a>(tool: &str, arguments: &'a serde_json::Value) -> Option<&'a str> {
    (tool == "invoke_subagent").then_some(())?;
    arguments
        .get("prompt")
        .or_else(|| arguments.get("Prompt"))?
        .as_str()
}

pub(super) fn search_query<'a>(
    tool: &str,
    arguments: &'a serde_json::Value,
) -> Option<Cow<'a, str>> {
    (tool == "search_web").then_some(())?;
    let query = arguments.get("query")?.as_str()?.trim();
    if query.is_empty() {
        return None;
    }
    Some(
        arguments
            .get("domain")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|domain| !domain.is_empty())
            .map_or(Cow::Borrowed(query), |domain| {
                Cow::Owned(format!("{query} site:{domain}"))
            }),
    )
}

pub(super) fn search_worker_query<'a>(system: &Message, user: &'a Message) -> Option<&'a str> {
    let instructions = system_text(system)?;
    (instructions.starts_with("You are a search engine bot.")
        && instructions.contains("You MUST perform a web search."))
    .then_some(())?;
    user_text(user).filter(|query| !query.is_empty())
}

pub(super) fn command_failed(tool: &str, content: &[ContentBlock]) -> Option<bool> {
    if tool != "run_command" {
        return None;
    }
    let Some(ContentBlock::Text { text, .. }) = content.first() else {
        return None;
    };
    // The client puts the command's exit status on the first line, before stdout and stderr.
    text.lines()
        .next()
        .and_then(|line| line.strip_prefix("Command exited with code "))
        .and_then(|code| code.strip_suffix('.'))
        .and_then(|code| code.parse::<i32>().ok())
        .map(|code| code != 0)
}

pub(super) struct Antigravity;

impl super::Agent for Antigravity {
    fn namespace(&self) -> &'static str {
        "antigravity"
    }

    fn products(&self) -> &'static [&'static str] {
        &["antigravity"]
    }

    fn infer_kind(&self, prompt: Prompt<'_>) -> Option<CallKind> {
        if prompt.user.is_some_and(|prompt| {
            prompt.starts_with(
                "You have been working on the task described above but have not yet completed",
            ) && prompt.contains("Wrap your response in <summary></summary> tags.")
        }) {
            return Some(CallKind::Compaction);
        }
        let instructions = prompt.instructions?;
        (instructions.starts_with("You are a conversation title generator.")
            && instructions.contains("Respond with ONLY a short conversation title"))
        .then_some(CallKind::Auxiliary)
    }

    fn resumed_history<'a>(&self, text: &'a str, message_index: usize) -> Option<&'a str> {
        (message_index == 0)
            .then(|| unwrapped(text, "<CONTEXT_SUMMARY>", "</CONTEXT_SUMMARY>"))
            .flatten()
    }

    fn summary<'a>(&self, reply: &'a str) -> Option<Summary<'a>> {
        unwrapped(reply, "<summary>", "</summary>").map(Summary::LineBlock)
    }

    fn interpret_event<'a>(&self, event: &'a Event) -> super::Telemetry<'a> {
        use super::telemetry::attr_text;
        let name = event.name.as_deref().unwrap_or_default();
        let attrs = &event.attributes;
        super::Telemetry {
            kind: telemetry_kind(name),
            turn: attr_text(attrs, "antigravity.execution_id"),
            response: attr_text(attrs, "gen_ai.response.id"),
            ..super::Telemetry::default()
        }
    }
}

fn telemetry_kind(name: &str) -> Option<super::telemetry::TelemetryKind> {
    use super::telemetry::TelemetryKind::{Context, Inference, Turn};
    Some(match name {
        "antigravity.execution.completed" => Turn,
        "antigravity.gen_ai.usage" => Inference,
        "antigravity.step.completed" => Context,
        _ => return None,
    })
}

pub(crate) fn deduplicate_matched_events(matched: &mut Vec<usize>, events: &[Event]) {
    if matched.len() < 2 {
        return;
    }
    // Antigravity emits both an interval and a log at its exact completion time.
    // Index only events attached to this call or action, independent of delivery order.
    let mut intervals = HashMap::<_, Vec<&Event>>::new();
    let key = |event: &Event, timestamp| {
        let trace = event.trace?;
        Some((trace.trace_id, trace.span_id?, timestamp))
    };
    for &i in matched.iter() {
        let event = &events[i];
        if event.source.as_deref() == Some("antigravity")
            && event.signal == Some(Signal::Interval)
            && event.annotation.is_none()
            && let Some(end) = event
                .duration_ns
                .and_then(|ns| event.timestamp_ns.checked_add(ns))
            && let Some(key) = key(event, end)
        {
            intervals.entry(key).or_default().push(event);
        }
    }
    if intervals.is_empty() {
        return;
    }
    matched.retain(|&i| {
        let event = &events[i];
        let mirrored = event.source.as_deref() == Some("antigravity")
            && event.signal == Some(Signal::Instant)
            && event.annotation.is_none()
            && event.duration_ns.is_none()
            && key(event, event.timestamp_ns)
                .and_then(|k| intervals.get(&k))
                .is_some_and(|matches| {
                    matches.iter().any(|span| {
                        event.name.is_some()
                            && event.name == span.name
                            && event.attributes == span.attributes
                            && event.trace.zip(span.trace).is_some_and(|(log, interval)| {
                                log.flags == interval.flags
                                    && (log.parent_span_id.is_none()
                                        || log.parent_span_id == interval.parent_span_id)
                            })
                    })
                });
        !mirrored
    });
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn launch_prompt_extracts_invoke_subagent_prompts() {
        assert_eq!(
            launch_prompt("invoke_subagent", &json!({"prompt": "inspect code"})),
            Some("inspect code")
        );
        assert_eq!(
            launch_prompt("invoke_subagent", &json!({"Prompt": "refactor tests"})),
            Some("refactor tests")
        );
        assert_eq!(
            launch_prompt(
                "invoke_subagent",
                &json!({"prompt": "lower", "Prompt": "upper"})
            ),
            Some("lower")
        );
        assert_eq!(
            launch_prompt("other_tool", &json!({"prompt": "ignored"})),
            None
        );
        assert_eq!(
            launch_prompt("invoke_subagent", &json!({"prompt": 42})),
            None
        );
        assert_eq!(launch_prompt("invoke_subagent", &json!({})), None);
    }

    #[test]
    fn wrapped_prompt_unwraps_system_message_content() {
        let message = "prefix\n<SYSTEM_MESSAGE>\n[Message] timestamp=2026-01-01 sender=abc content=do the task\n</SYSTEM_MESSAGE>";
        assert_eq!(wrapped_prompt(message), Some("do the task"));
        assert_eq!(
            wrapped_prompt("<SYSTEM_MESSAGE>[Message] sender=abc content=   </SYSTEM_MESSAGE>"),
            None
        );
        assert_eq!(wrapped_prompt("plain user prompt"), None);
    }
}
