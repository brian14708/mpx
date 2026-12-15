use std::{borrow::Cow, collections::HashMap};

use crate::{
    CodecContext, Result,
    response::{has_tool_calls, normalize_tool_stop_reason},
};
use mpx_model::{
    Block, BlockDelta, DiagnosticKind, ModelRequest, ModelResponse, Protocol, Replay, StreamEvent,
};

pub(crate) fn project_request(
    request: &mut Cow<'_, ModelRequest>,
    target: Protocol,
    cx: &CodecContext,
) -> Result<()> {
    let projection = Projection { target, cx };
    if !request
        .messages
        .iter()
        .any(|message| projection.needs_projection(&message.content))
    {
        return Ok(());
    }
    let messages = std::mem::take(&mut request.to_mut().messages);
    let mut kept = Vec::with_capacity(messages.len());
    for (position, mut message) in messages.into_iter().enumerate() {
        if !projection.needs_projection(&message.content) {
            kept.push(message);
            continue;
        }
        projection.content(&mut message.content, || {
            format!("messages[{position}].content")
        })?;
        // A message whose only content was foreign is dropped entirely.
        if !message.content.is_empty() {
            kept.push(message);
        }
    }
    request.to_mut().messages = kept;
    Ok(())
}

pub(crate) fn project_response(
    response: &mut ModelResponse,
    target: Protocol,
    cx: &CodecContext,
) -> Result<()> {
    let projection = Projection { target, cx };
    if !projection.needs_projection(&response.content) {
        return Ok(());
    }
    for (index, block) in std::mem::take(&mut response.content)
        .into_iter()
        .enumerate()
    {
        let projected = projection.project(block, || format!("response.content[{index}]"))?;
        let _ = append(&mut response.content, projected);
    }
    response.stop_reason = normalize_tool_stop_reason(
        std::mem::take(&mut response.stop_reason),
        has_tool_calls(&response.content),
    );
    Ok(())
}

/// The result of projecting one block into the target protocol.
enum Projected {
    /// The block was kept, with any nested content projected in place.
    Kept(Block),
    /// A foreign native block was replaced by its fallback content.
    Replaced(Vec<Block>),
}

/// Appends the projected block or replacement blocks, returning whether the
/// original block was replaced.
fn append(content: &mut Vec<Block>, projected: Projected) -> bool {
    match projected {
        Projected::Kept(block) => {
            content.push(block);
            false
        }
        Projected::Replaced(blocks) => {
            content.extend(blocks);
            true
        }
    }
}

struct Projection<'a> {
    target: Protocol,
    cx: &'a CodecContext,
}

impl Projection<'_> {
    fn is_foreign(&self, block: &Block) -> bool {
        matches!(block.replay(self.target), Replay::Fallback | Replay::Drop)
    }

    fn needs_projection(&self, content: &[Block]) -> bool {
        content.iter().any(|block| match block {
            Block::Text(text) => text.annotations().iter().any(|a| a.protocol != self.target),
            Block::ToolResult(mpx_model::ToolResultBlock {
                output: mpx_model::ToolOutput::Content(content),
                ..
            }) => self.needs_projection(content),
            block => self.is_foreign(block),
        })
    }

    /// Projects `block`, formatting its diagnostic path only when it changes.
    fn project(&self, block: Block, path: impl FnOnce() -> String) -> Result<Projected> {
        if !self.needs_projection(std::slice::from_ref(&block)) {
            return Ok(Projected::Kept(block));
        }
        self.block(block, &path())
    }

    fn content(&self, content: &mut Vec<Block>, path: impl FnOnce() -> String) -> Result<()> {
        if !self.needs_projection(content) {
            return Ok(());
        }
        let path = path();
        for (index, block) in std::mem::take(content).into_iter().enumerate() {
            let projected = self.project(block, || format!("{path}[{index}]"))?;
            append(content, projected);
        }
        Ok(())
    }

    fn block(&self, mut block: Block, path: &str) -> Result<Projected> {
        match block {
            Block::Text(ref mut text) => {
                self.cx.diagnose(
                    DiagnosticKind::Dropped,
                    self.target,
                    format!("{path}.annotations"),
                    "foreign text annotations have no native representation",
                )?;
                text.retain_annotations(|a| a.protocol == self.target);
                Ok(Projected::Kept(block))
            }
            Block::Native(mpx_model::NativeBlock {
                protocol,
                mut fallback,
                ..
            }) if protocol != self.target => {
                self.content(&mut fallback, || format!("{path}.fallback"))?;
                let (kind, detail) = if fallback.is_empty() {
                    (DiagnosticKind::Dropped, "has no fallback content")
                } else {
                    (DiagnosticKind::Fallback, "was replaced by fallback content")
                };
                self.cx.diagnose(
                    kind,
                    self.target,
                    path,
                    format!("native {protocol} block {detail}"),
                )?;
                Ok(Projected::Replaced(fallback))
            }
            Block::ToolResult(mut result) => {
                if let mpx_model::ToolOutput::Content(content) = result.output {
                    let mut parts = content.into_blocks();
                    self.content(&mut parts, || format!("{path}.content"))?;
                    result.output = mpx_model::ToolOutput::content(parts).map_err(|nested| {
                        crate::Error::invalid_request(
                            self.target,
                            format!("tool result `{}` contains a {nested}", result.call_id),
                        )
                    })?;
                }
                Ok(Projected::Kept(Block::ToolResult(result)))
            }
            block => Ok(Projected::Kept(block)),
        }
    }
}

pub(crate) struct StreamProjection {
    target: Protocol,
    indices: HashMap<u32, BlockIndex>,
    redacted: std::collections::HashSet<u32>,
    next_index: u32,
    changed: bool,
    saw_tool_call: bool,
    pending: Vec<StreamEvent>,
}

/// What happened to an upstream stream block index.
enum BlockIndex {
    /// The block was dropped and its deltas must not be forwarded.
    Dropped,
    /// The block was forwarded under a client index.
    Mapped(u32, Option<mpx_model::BlockKind>),
}

impl StreamProjection {
    pub(crate) fn new(target: Protocol) -> Self {
        Self {
            target,
            indices: HashMap::new(),
            redacted: std::collections::HashSet::new(),
            next_index: 0,
            changed: false,
            saw_tool_call: false,
            pending: Vec::new(),
        }
    }

    /// Projects one upstream event, returning the events to forward in order.
    pub(crate) fn push(
        &mut self,
        event: StreamEvent,
        cx: &CodecContext,
    ) -> Result<impl Iterator<Item = StreamEvent> + '_> {
        self.queue(event, cx)?;
        Ok(self.pending.drain(..))
    }

    fn queue(&mut self, event: StreamEvent, cx: &CodecContext) -> Result<()> {
        match event {
            StreamEvent::MessageStart { .. } => {
                self.indices.clear();
                self.redacted.clear();
                self.pending.push(event);
            }
            StreamEvent::BlockStart { index, block } => self.start(index, block, cx)?,
            StreamEvent::BlockDelta { index, delta } => {
                if let Some(BlockIndex::Mapped(_, Some(kind))) = self.indices.get(&index)
                    && !delta.applies_to(*kind)
                {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        self.target,
                        format!("response.content[{index}]"),
                        format!("incompatible delta for {kind} block"),
                    )?;
                    return Ok(());
                }
                let mapped = match self.indices.get(&index) {
                    Some(BlockIndex::Dropped) => return Ok(()),
                    Some(BlockIndex::Mapped(mapped, _)) => Some(*mapped),
                    None => None,
                };
                if matches!(delta, BlockDelta::Redacted) {
                    self.redacted.insert(index);
                } else if self.redacted.contains(&index)
                    && matches!(
                        delta,
                        BlockDelta::Reasoning(_) | BlockDelta::SummaryPart { .. }
                    )
                {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        self.target,
                        format!("response.content[{index}]"),
                        "text delta on redacted reasoning was discarded",
                    )?;
                    return Ok(());
                }
                if let BlockDelta::Annotation(annotation) = &delta
                    && annotation.protocol != self.target
                {
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        self.target,
                        format!("response.content[{index}].annotations"),
                        "foreign annotation delta has no native representation",
                    )?;
                    return Ok(());
                }
                if let BlockDelta::Native { protocol, .. } = &delta
                    && *protocol != self.target
                {
                    if mapped.is_none() {
                        self.indices.insert(index, BlockIndex::Dropped);
                    }
                    cx.diagnose(
                        DiagnosticKind::Dropped,
                        self.target,
                        format!("response.content[{index}].delta"),
                        format!("native {protocol} stream delta has no fallback"),
                    )?;
                } else {
                    let mapped = mapped.unwrap_or_else(|| self.allocate(index, None));
                    self.pending.push(StreamEvent::BlockDelta {
                        index: mapped,
                        delta,
                    });
                }
            }
            StreamEvent::BlockMetadata { index, extensions } => {
                if let Some(BlockIndex::Mapped(index, _)) = self.indices.get(&index) {
                    self.pending.push(StreamEvent::BlockMetadata {
                        index: *index,
                        extensions,
                    });
                }
            }
            StreamEvent::BlockStop { index } => {
                if let Some(index) = self.mapped(index) {
                    self.pending.push(StreamEvent::BlockStop { index });
                }
            }
            StreamEvent::MessageStop { stop_reason } if self.changed => {
                self.pending.push(StreamEvent::MessageStop {
                    stop_reason: normalize_tool_stop_reason(stop_reason, self.saw_tool_call),
                });
            }
            event => self.pending.push(event),
        }
        Ok(())
    }

    fn start(&mut self, index: u32, block: Block, cx: &CodecContext) -> Result<()> {
        let projection = Projection {
            target: self.target,
            cx,
        };
        if block
            .as_reasoning()
            .is_some_and(|part| part.content().is_redacted())
        {
            self.redacted.insert(index);
        } else {
            self.redacted.remove(&index);
        }
        match projection.project(block, || format!("response.content[{index}]"))? {
            Projected::Kept(block) => self.forward_start(index, block),
            Projected::Replaced(blocks) => {
                self.changed = true;
                self.indices.insert(index, BlockIndex::Dropped);
                for block in blocks {
                    let index = self.next();
                    let (block, delta) = block.into_stream_block();
                    self.emit_start(index, block);
                    if let Some(delta) = delta {
                        self.pending.push(StreamEvent::BlockDelta { index, delta });
                    }
                    self.pending.push(StreamEvent::BlockStop { index });
                }
            }
        }
        Ok(())
    }

    fn forward_start(&mut self, index: u32, block: Block) {
        let mapped = self.allocate(index, Some(block.kind()));
        self.emit_start(mapped, block);
    }

    fn emit_start(&mut self, index: u32, block: Block) {
        self.saw_tool_call |= has_tool_calls(std::slice::from_ref(&block));
        self.pending.push(StreamEvent::BlockStart { index, block });
    }

    /// Returns the client index for an upstream block, allocating one if needed.
    fn mapped(&mut self, index: u32) -> Option<u32> {
        match self.indices.get(&index) {
            Some(BlockIndex::Dropped) => None,
            Some(BlockIndex::Mapped(mapped, _)) => Some(*mapped),
            None => Some(self.allocate(index, None)),
        }
    }

    fn allocate(&mut self, index: u32, kind: Option<mpx_model::BlockKind>) -> u32 {
        let mapped = self.next();
        self.indices.insert(index, BlockIndex::Mapped(mapped, kind));
        mapped
    }

    const fn next(&mut self) -> u32 {
        let index = self.next_index;
        self.next_index = index.saturating_add(1);
        index
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CodecContext;

    #[test]
    fn foreign_native_delta_does_not_poison_open_block() {
        let cx = CodecContext::default();
        let mut projection = StreamProjection::new(Protocol::ChatCompletions);

        let started = projection
            .push(
                StreamEvent::BlockStart {
                    index: 0,
                    block: Block::text("hello"),
                },
                &cx,
            )
            .expect("start")
            .count();
        assert_eq!(started, 1);

        let native = projection
            .push(
                StreamEvent::BlockDelta {
                    index: 0,
                    delta: BlockDelta::Native {
                        protocol: Protocol::Messages,
                        json: serde_json::json!({"type": "citations_delta"}),
                    },
                },
                &cx,
            )
            .expect("native delta")
            .count();
        assert_eq!(native, 0);

        let text = projection
            .push(
                StreamEvent::BlockDelta {
                    index: 0,
                    delta: BlockDelta::Text(" world".to_owned()),
                },
                &cx,
            )
            .expect("subsequent text delta")
            .count();
        assert_eq!(text, 1);

        let stop: Vec<_> = projection
            .push(StreamEvent::BlockStop { index: 0 }, &cx)
            .expect("block stop")
            .collect();
        assert_eq!(stop, vec![StreamEvent::BlockStop { index: 0 }]);
    }
}
