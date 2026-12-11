use std::{borrow::Cow, collections::HashMap};

use crate::{
    AdapterContext, BlockDelta, ContentBlock, DiagnosticKind, ModelRequest, ModelResponse,
    Protocol, Result, StreamEvent,
    response::{has_tool_calls, into_stream_block, normalize_tool_stop_reason},
};

pub(crate) fn project_request(
    request: &mut Cow<'_, ModelRequest>,
    target: Protocol,
    cx: &AdapterContext,
) -> Result<()> {
    let projection = Projection { target, cx };
    if !request
        .messages
        .iter()
        .any(|message| projection.has_foreign(&message.content))
    {
        return Ok(());
    }
    let messages = std::mem::take(&mut request.to_mut().messages);
    let mut kept = Vec::with_capacity(messages.len());
    for (position, mut message) in messages.into_iter().enumerate() {
        if !projection.has_foreign(&message.content) {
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
    cx: &AdapterContext,
) -> Result<()> {
    let projection = Projection { target, cx };
    if !projection.has_foreign(&response.content) {
        return Ok(());
    }
    let mut scores = std::mem::take(&mut response.logprobs);
    for (index, block) in std::mem::take(&mut response.content)
        .into_iter()
        .enumerate()
    {
        let position = response.content.len();
        let projected = projection.project(block, || format!("response.content[{index}]"))?;
        let replaced = append(&mut response.content, projected);
        if let Some(scores) = scores.remove(&index) {
            if replaced {
                cx.diagnose(
                    DiagnosticKind::Dropped,
                    target,
                    format!("response.logprobs[{index}]"),
                    "token scores belong to the original native block",
                )?;
            } else {
                response.logprobs.insert(position, scores);
            }
        }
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
    Kept(ContentBlock),
    /// A foreign native block was replaced by its fallback content.
    Replaced(Vec<ContentBlock>),
}

/// Appends the projected block or replacement blocks, returning whether the
/// original block was replaced.
fn append(content: &mut Vec<ContentBlock>, projected: Projected) -> bool {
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
    cx: &'a AdapterContext,
}

impl Projection<'_> {
    fn is_foreign(&self, block: &ContentBlock) -> bool {
        matches!(block, ContentBlock::Native { protocol, .. } if *protocol != self.target)
    }

    fn has_foreign(&self, content: &[ContentBlock]) -> bool {
        content.iter().any(|block| match block {
            ContentBlock::ToolResult { content, .. } => self.has_foreign(content),
            block => self.is_foreign(block),
        })
    }

    /// Projects `block`, formatting its diagnostic path only when it changes.
    fn project(&self, block: ContentBlock, path: impl FnOnce() -> String) -> Result<Projected> {
        if !self.has_foreign(std::slice::from_ref(&block)) {
            return Ok(Projected::Kept(block));
        }
        self.block(block, &path())
    }

    fn content(
        &self,
        content: &mut Vec<ContentBlock>,
        path: impl FnOnce() -> String,
    ) -> Result<()> {
        if !self.has_foreign(content) {
            return Ok(());
        }
        let path = path();
        for (index, block) in std::mem::take(content).into_iter().enumerate() {
            let projected = self.project(block, || format!("{path}[{index}]"))?;
            append(content, projected);
        }
        Ok(())
    }

    fn block(&self, mut block: ContentBlock, path: &str) -> Result<Projected> {
        match block {
            ContentBlock::Native {
                protocol,
                mut fallback,
                ..
            } if protocol != self.target => {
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
            ContentBlock::ToolResult {
                ref mut content, ..
            } => {
                self.content(content, || format!("{path}.content"))?;
                Ok(Projected::Kept(block))
            }
            block => Ok(Projected::Kept(block)),
        }
    }
}

pub(crate) struct StreamProjection {
    target: Protocol,
    indices: HashMap<u32, BlockIndex>,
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
    Mapped(u32),
}

impl StreamProjection {
    pub(crate) fn new(target: Protocol) -> Self {
        Self {
            target,
            indices: HashMap::new(),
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
        cx: &AdapterContext,
    ) -> Result<impl Iterator<Item = StreamEvent> + '_> {
        self.queue(event, cx)?;
        Ok(self.pending.drain(..))
    }

    fn queue(&mut self, event: StreamEvent, cx: &AdapterContext) -> Result<()> {
        match event {
            StreamEvent::MessageStart { .. } => {
                self.indices.clear();
                self.pending.push(event);
            }
            StreamEvent::BlockStart { index, block } => self.start(index, block, cx)?,
            StreamEvent::BlockDelta { index, delta } => {
                let mapped = match self.indices.get(&index) {
                    Some(BlockIndex::Dropped) => return Ok(()),
                    Some(BlockIndex::Mapped(mapped)) => Some(*mapped),
                    None => None,
                };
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
                    let mapped = mapped.unwrap_or_else(|| self.allocate(index));
                    self.pending.push(StreamEvent::BlockDelta {
                        index: mapped,
                        delta,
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

    fn start(&mut self, index: u32, block: ContentBlock, cx: &AdapterContext) -> Result<()> {
        let projection = Projection {
            target: self.target,
            cx,
        };
        match projection.project(block, || format!("response.content[{index}]"))? {
            Projected::Kept(block) => self.forward_start(index, block),
            Projected::Replaced(blocks) => {
                self.changed = true;
                self.indices.insert(index, BlockIndex::Dropped);
                for block in blocks {
                    let index = self.next();
                    let (block, delta) = into_stream_block(block);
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

    fn forward_start(&mut self, index: u32, block: ContentBlock) {
        let mapped = self.allocate(index);
        self.emit_start(mapped, block);
    }

    fn emit_start(&mut self, index: u32, block: ContentBlock) {
        self.saw_tool_call |= has_tool_calls(std::slice::from_ref(&block));
        self.pending.push(StreamEvent::BlockStart { index, block });
    }

    /// Returns the client index for an upstream block, allocating one if needed.
    fn mapped(&mut self, index: u32) -> Option<u32> {
        match self.indices.get(&index) {
            Some(BlockIndex::Dropped) => None,
            Some(BlockIndex::Mapped(mapped)) => Some(*mapped),
            None => Some(self.allocate(index)),
        }
    }

    fn allocate(&mut self, index: u32) -> u32 {
        let mapped = self.next();
        self.indices.insert(index, BlockIndex::Mapped(mapped));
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
    use crate::AdapterContext;

    #[test]
    fn foreign_native_delta_does_not_poison_open_block() {
        let cx = AdapterContext::default();
        let mut projection = StreamProjection::new(Protocol::ChatCompletions);

        let started = projection
            .push(
                StreamEvent::BlockStart {
                    index: 0,
                    block: ContentBlock::text("hello"),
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
