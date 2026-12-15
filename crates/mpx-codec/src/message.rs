use crate::CodecContext;
use mpx_model::{Block, DiagnosticKind, Message, Protocol, Role};

pub(crate) fn stamp_protocol(message: &mut Message, protocol: Protocol) {
    if message.has_extensions() {
        message.protocol.get_or_insert(protocol);
    } else {
        message.protocol = None;
    }
}

/// Splits off consecutive leading system and developer messages.
pub(crate) fn split_instruction_prefix(messages: &[Message]) -> (&[Message], &[Message]) {
    let end = messages
        .iter()
        .position(|message| !message.role.is_instruction())
        .unwrap_or(messages.len());
    messages.split_at(end)
}

/// Carries an instruction in place on a wire without an instruction role.
pub(crate) fn instruction_reminder(
    message: &Message,
    protocol: Protocol,
    path: impl Into<String>,
    cx: &CodecContext,
) -> crate::Result<Message> {
    cx.diagnose(
        DiagnosticKind::Approximated,
        protocol,
        path,
        "an in-conversation instruction was sent as a user reminder",
    )?;
    let plain_text: Option<Vec<_>> = message
        .content
        .iter()
        .map(|block| {
            let part = block.as_text()?;
            part.is_plain().then_some(part.text())
        })
        .collect();
    let content = plain_text.map_or_else(
        || {
            let mut blocks = Vec::with_capacity(message.content.len() + 2);
            blocks.push(Block::text("<system-reminder>\n"));
            blocks.extend(message.content.iter().cloned());
            blocks.push(Block::text("\n</system-reminder>"));
            blocks
        },
        |text| {
            vec![Block::text(format!(
                "<system-reminder>\n{}\n</system-reminder>",
                text.join("\n")
            ))]
        },
    );
    Ok(Message::new(Role::User, content))
}

pub(crate) fn split_tool_results(message: Message, source: Role, output: &mut Vec<Message>) {
    if message.role.value() != Some(&source) {
        output.push(message);
        return;
    }
    let mut role = message.role.clone();
    let source_role = message.role.clone();
    let tool_role = message.role.clone().with_value(Role::Tool);
    let mut content = Vec::new();
    for block in message.content {
        let next_role = if matches!(block, Block::ToolResult(_)) {
            tool_role.clone()
        } else {
            source_role.clone()
        };
        if next_role != role && !content.is_empty() {
            output.push(
                Message::builder()
                    .role(role)
                    .content(std::mem::take(&mut content))
                    .maybe_protocol(message.protocol)
                    .build(),
            );
        }
        role = next_role;
        content.push(block);
    }
    if !content.is_empty() {
        output.push(
            Message::builder()
                .role(role)
                .content(content)
                .maybe_protocol(message.protocol)
                .extensions(message.extensions)
                .build(),
        );
    }
}
