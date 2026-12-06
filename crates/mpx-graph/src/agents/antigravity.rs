use super::builtin::unwrapped;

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

pub(super) fn produced_summary(reply: &str) -> Option<&str> {
    unwrapped(reply, "<summary>", "</summary>")
}

pub(super) fn main_thread_hint(text: &str) -> bool {
    text.trim_start().starts_with("<USER_REQUEST>")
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
