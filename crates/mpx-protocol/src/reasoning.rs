//! Provider reasoning settings and history repair.

use crate::{ContentBlock, Message, ReasoningEffort, ReasoningSummary, Role};

pub(crate) fn parse_provider_effort(text: &str) -> crate::EnumToken<ReasoningEffort> {
    let value = match text.trim().to_ascii_lowercase().as_str() {
        "none" | "disabled" => Some(ReasoningEffort::Off),
        "extra_high" => Some(ReasoningEffort::XHigh),
        "ultra" => Some(ReasoningEffort::Max),
        label => label.parse().ok(),
    };
    crate::EnumToken::from_parsed(value, text.to_owned())
}

pub(crate) fn provider_effort_label(effort: &ReasoningEffort) -> &str {
    match effort {
        ReasoningEffort::Off => "none",
        effort => effort.as_ref(),
    }
}

pub(crate) fn provider_effort_text(effort: &crate::EnumToken<ReasoningEffort>) -> &str {
    effort
        .value()
        .map_or_else(|| effort.text(), provider_effort_label)
}

pub(crate) fn parse_provider_summary(text: &str) -> crate::EnumToken<ReasoningSummary> {
    let value = match text.trim().to_ascii_lowercase().as_str() {
        "off" | "hidden" | "omitted" => Some(ReasoningSummary::None),
        label => label.parse().ok(),
    };
    crate::EnumToken::from_parsed(value, text.to_owned())
}

/// Finds the block an Anthropic invalid-signature refusal names.
///
/// Claude signs a thinking block for the conversation and account that made
/// it, and refuses a request replaying one it does not accept with HTTP 400:
/// ``messages.3.content.20: Invalid `signature` in `thinking` block``, or
/// "bound to a different conversation". Returns the message and content
/// indices from the `messages.N.content.M` path of such a refusal, or `None`
/// for any other error message.
///
/// The indices count the Messages wire request, which can differ slightly
/// from [`crate::ModelRequest::messages`] (system messages and merged turns);
/// [`strip_reasoning_from`] removes every later reasoning block too, so
/// passing an earlier position only removes more.
#[must_use]
pub fn invalid_signature_position(message: &str) -> Option<(usize, usize)> {
    let normalized = message.replace('`', "").to_ascii_lowercase();
    let refused = [
        "invalid signature in thinking block",
        "bound to a different conversation",
        "not created in this conversation",
        "invalid data in redacted_thinking block",
    ]
    .iter()
    .any(|phrase| normalized.contains(phrase));
    if !refused {
        return None;
    }
    let mut rest = normalized.as_str();
    while let Some(at) = rest.find("messages.") {
        rest = &rest[at + "messages.".len()..];
        let Some((message, after)) = leading_number(rest) else {
            continue;
        };
        let Some(after) = after.strip_prefix(".content.") else {
            continue;
        };
        if let Some((block, _)) = leading_number(after) {
            return Some((message, block));
        }
    }
    None
}

fn leading_number(text: &str) -> Option<(usize, &str)> {
    let end = text
        .find(|ch: char| !ch.is_ascii_digit())
        .unwrap_or(text.len());
    Some((text[..end].parse().ok()?, &text[end..]))
}

/// Removes reasoning from `messages[message].content[block]` onward.
///
/// Every reasoning block at or after the position is removed, in that
/// message and all later ones: a signature covers the turns before it, so
/// blocks after a refused one are refused too. An assistant message left
/// with no content is removed. Other content is unchanged. Returns the
/// number of reasoning blocks removed.
pub fn strip_reasoning_from(messages: &mut Vec<Message>, message: usize, block: usize) -> usize {
    let mut removed = 0;
    for (index, current) in messages.iter_mut().enumerate().skip(message) {
        let first = if index == message { block } else { 0 };
        let mut position = 0;
        current.content.retain(|content| {
            let keep = position < first || !matches!(content, ContentBlock::Reasoning { .. });
            position += 1;
            removed += usize::from(!keep);
            keep
        });
    }
    if removed > 0 {
        let mut index = 0;
        messages.retain(|current| {
            let keep =
                index < message || !current.role.is(Role::Assistant) || !current.content.is_empty();
            index += 1;
            keep
        });
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::{
        invalid_signature_position, parse_provider_effort, parse_provider_summary,
        strip_reasoning_from,
    };
    use crate::{
        ContentBlock, EnumToken, Message, ReasoningEffort, ReasoningSeal, ReasoningSummary, Role,
    };
    use serde_json::json;

    #[test]
    fn recognized_and_unknown_tokens_round_trip_through_the_model() {
        for (text, value, expected) in [
            ("max", Some(ReasoningEffort::Max), json!("max")),
            ("ultra", Some(ReasoningEffort::Max), json!("max")),
            (" HIGH ", Some(ReasoningEffort::High), json!("high")),
            ("vendor", None, json!(null)),
        ] {
            let token = parse_provider_effort(text);
            assert_eq!(token.value().copied(), value);
            assert_eq!(token.text(), text);
            let model = json!({"value":expected,"text":text});
            assert_eq!(serde_json::to_value(&token).unwrap(), model);
            assert_eq!(
                serde_json::from_value::<EnumToken<ReasoningEffort>>(model).unwrap(),
                token
            );
        }
        assert!(parse_provider_effort("ultra").is(ReasoningEffort::Max));
        let token = parse_provider_summary("hidden");
        assert_eq!(
            token,
            EnumToken::with_text(ReasoningSummary::None, "hidden")
        );
        assert_eq!(EnumToken::from(ReasoningSummary::None).text(), "none");
    }

    fn thinking(text: &str) -> ContentBlock {
        ContentBlock::Reasoning {
            text: text.to_owned(),
            summary: Vec::new(),
            seal: Some(ReasoningSeal::new(crate::Protocol::Messages, "sig")),
            redacted: false,
            extra: None,
        }
    }

    #[test]
    fn refusal_names_the_refused_block() {
        assert_eq!(
            invalid_signature_position(
                "messages.3.content.20: Invalid `signature` in `thinking` block. The block is \
                 bound to a different conversation."
            ),
            Some((3, 20))
        );
        assert_eq!(
            invalid_signature_position("messages.1.content.0: Invalid signature in thinking block"),
            Some((1, 0))
        );
        assert_eq!(
            invalid_signature_position("messages.1.content.0: Field required"),
            None
        );
        assert_eq!(
            invalid_signature_position("Invalid signature in thinking block"),
            None
        );
    }

    #[test]
    fn reasoning_from_the_position_onward_is_removed() {
        let mut messages = vec![
            Message::text(Role::User, "q"),
            Message {
                role: Role::Assistant.into(),
                content: vec![thinking("a"), ContentBlock::text("x"), thinking("b")],
                extra: None,
            },
            Message::text(Role::User, "q2"),
            Message {
                role: Role::Assistant.into(),
                content: vec![thinking("c")],
                extra: None,
            },
            Message::text(Role::User, "q3"),
        ];
        assert_eq!(strip_reasoning_from(&mut messages, 1, 1), 2);
        assert_eq!(messages.len(), 4);
        assert_eq!(
            messages[1].content,
            vec![thinking("a"), ContentBlock::text("x")]
        );
        assert_eq!(messages[3], Message::text(Role::User, "q3"));
    }
}
