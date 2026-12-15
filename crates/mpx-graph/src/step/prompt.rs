//! Match carried prompts only while projecting a replacement context.

use std::collections::{HashMap, VecDeque};

use mpx_model::{Block, Message, Role};

use super::{Projection, Step, StepPart, StepSource};

/// A prompt can be resubmitted with a different message ID. Keep its role
/// (including the distinction between system and developer) and ordered blocks.
#[derive(Clone, Copy)]
pub(super) struct Prompt<'a> {
    source: StepSource,
    role: &'a str,
    blocks: &'a [Block],
}

impl<'a> Prompt<'a> {
    pub(super) fn new(message: &'a Message) -> Option<Self> {
        let source = match message.role.value()? {
            Role::User => StepSource::User,
            Role::System if !message.is_request_instruction() => StepSource::System,
            _ => return None,
        };
        let blocks = message.content.as_slice();
        // Leave tool activity and opaque client events in the trajectory,
        // even when they arrived in a user or system message.
        let plain = blocks.iter().all(|block| {
            matches!(
                block,
                Block::Text(_)
                    | Block::Json(_)
                    | Block::Image(_)
                    | Block::File(_)
                    | Block::Audio(_)
            )
        });
        if blocks.is_empty() || !plain {
            return None;
        }
        Some(Self {
            source,
            role: message.role.text(),
            blocks,
        })
    }

    // The first block narrows the search. Always compare the actual blocks.
    fn first_text(self) -> Option<&'a str> {
        match self.blocks.first()? {
            Block::Text(text) => Some(text.text()),
            _ => None,
        }
    }
}

#[derive(Default)]
pub(super) struct PreviousPrompts<'a> {
    by_first_text: HashMap<Option<&'a str>, VecDeque<(Prompt<'a>, usize)>>,
}

impl<'a> PreviousPrompts<'a> {
    pub(super) fn take(prompts: &mut Vec<(Prompt<'a>, usize)>) -> Self {
        let mut previous = Self::default();
        for (prompt, id) in prompts.drain(..) {
            previous
                .by_first_text
                .entry(prompt.first_text())
                .or_default()
                .push_back((prompt, id));
        }
        // Prefer a complete instruction to a shorter prefix. Equal prompts
        // are consumed once each, in their original order.
        for group in previous.by_first_text.values_mut() {
            group
                .make_contiguous()
                .sort_by_key(|(prompt, _)| std::cmp::Reverse(prompt.blocks.len()));
        }
        previous
    }

    fn consume(&mut self, incoming: Prompt<'a>) -> Option<(Prompt<'a>, usize)> {
        let group = self.by_first_text.get_mut(&incoming.first_text())?;
        let index = group.iter().position(|(previous, _)| {
            incoming.source == previous.source
                && incoming.role == previous.role
                && (incoming.source == StepSource::System
                    || incoming.blocks.len() == previous.blocks.len())
                && incoming.blocks.starts_with(previous.blocks)
        })?;
        group.remove(index)
    }
}

impl<'a> Projection<'a> {
    pub(super) fn push_prompt(&mut self, prompt: Prompt<'a>) {
        let id = self.steps.len() + 1;
        let mut step = Step::builder()
            .step_id(id)
            .source(prompt.source)
            .content(prompt.blocks.iter().cloned().map(StepPart::Block).collect())
            .build();
        if prompt.source == StepSource::System {
            step.extensions = super::instruction_context(prompt.role, false);
        }
        self.steps.push(step);
        self.prompts.push((prompt, id));
    }

    pub(super) fn replace_prompt(
        &mut self,
        mut prompt: Prompt<'a>,
        previous: &mut PreviousPrompts<'a>,
        replayed: &mut Vec<usize>,
    ) {
        // Only system messages can bundle intact earlier instructions with
        // new blocks. A user prompt must match as a whole.
        let mut offset = 0;
        while offset < prompt.blocks.len() {
            let rest = Prompt {
                blocks: &prompt.blocks[offset..],
                ..prompt
            };
            if let Some((original, id)) = previous.consume(rest) {
                if offset > 0 {
                    self.push_prompt(Prompt {
                        blocks: &prompt.blocks[..offset],
                        ..prompt
                    });
                }
                replayed.push(id);
                self.prompts.push((original, id));
                prompt.blocks = &rest.blocks[original.blocks.len()..];
                offset = 0;
            } else if prompt.source == StepSource::System {
                offset += 1;
            } else {
                break;
            }
        }
        if !prompt.blocks.is_empty() {
            self.push_prompt(prompt);
        }
    }
}
