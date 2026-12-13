use std::borrow::Cow;

use mpx_protocol::Message;

use super::builtin::{system_text, unwrapped, user_text};

pub(super) const fn matches_user_agent(product: &str) -> bool {
    product.eq_ignore_ascii_case("antigravity")
}

pub(super) fn replacement_summary(text: &str, message_index: usize) -> Option<&str> {
    (message_index == 0)
        .then(|| unwrapped(text, "<CONTEXT_SUMMARY>", "</CONTEXT_SUMMARY>"))
        .flatten()
}

pub(super) fn is_summary_prompt(prompt: &str) -> bool {
    prompt
        .starts_with("You have been working on the task described above but have not yet completed")
        && prompt.contains("Wrap your response in <summary></summary> tags.")
}

pub(super) fn is_auxiliary_instructions(instructions: &str) -> bool {
    instructions.starts_with("You are a conversation title generator.")
        && instructions.contains("Respond with ONLY a short conversation title")
}

pub(super) fn produced_summary(reply: &str) -> Option<&str> {
    unwrapped(reply, "<summary>", "</summary>")
}

pub(super) fn main_thread_hint(text: &str) -> bool {
    text.trim_start().starts_with("<USER_REQUEST>")
}

pub(super) fn replay_instructions(text: &str) -> Option<String> {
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
