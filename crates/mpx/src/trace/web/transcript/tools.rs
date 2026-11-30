use std::collections::{HashMap, HashSet};

use mpx_protocol::{ContentBlock, ToolExecutor};
use topcoat::{
    Result,
    context::Cx,
    view::{BoxView, ViewExt, view},
};

use super::{content, message_anchor};

type Position = (usize, usize);

#[derive(Clone, Copy)]
struct CallLocation {
    position: Position,
    ambiguous: bool,
}

pub(super) struct ToolResult<'a> {
    position: Position,
    body: &'a [ContentBlock],
    is_error: bool,
}

#[derive(Default)]
pub(super) struct Pairs<'a> {
    paired_results: HashSet<Position>,
    results_for_call: HashMap<Position, Vec<ToolResult<'a>>>,
    moved_messages: HashSet<usize>,
    message_count: usize,
}

impl<'a> Pairs<'a> {
    pub(super) fn new(
        message_count: usize,
        messages: impl IntoIterator<Item = (usize, &'a [ContentBlock])>,
    ) -> Self {
        let mut pairs = Self {
            message_count,
            ..Self::default()
        };
        let mut recent = HashMap::<_, CallLocation>::new();
        for (message, blocks) in messages {
            let mut paired = 0;
            for (index, block) in blocks.iter().enumerate() {
                let position = (message, index);
                match block {
                    ContentBlock::ToolCall { id, .. } => {
                        // Follow the graph's nearest preceding call rule. Duplicate
                        // IDs within that message leave the result ambiguous.
                        if let Some(call) = recent.get_mut(id).filter(|c| c.position.0 == message) {
                            call.ambiguous = true;
                        } else {
                            recent.insert(
                                id,
                                CallLocation {
                                    position,
                                    ambiguous: false,
                                },
                            );
                        }
                    }
                    ContentBlock::ToolResult {
                        call_id,
                        content,
                        is_error,
                        ..
                    } => {
                        if let Some(call) = recent.get(call_id).filter(|c| !c.ambiguous) {
                            paired += 1;
                            pairs.paired_results.insert(position);
                            pairs
                                .results_for_call
                                .entry(call.position)
                                .or_default()
                                .push(ToolResult {
                                    position,
                                    body: content,
                                    is_error: *is_error,
                                });
                        }
                    }
                    _ => {}
                }
            }
            if message != 0 && paired != 0 && paired == blocks.len() {
                pairs.moved_messages.insert(message);
            }
        }
        pairs
    }

    pub(super) fn is_paired_result(&self, position: Position) -> bool {
        self.paired_results.contains(&position)
    }

    pub(super) fn message_moved(&self, offset: usize) -> bool {
        self.moved_messages.contains(&offset)
    }
}

pub(super) fn anchor((message, block): Position) -> String {
    format!("tool-{message}-{block}")
}

const fn result_label(is_error: bool) -> &'static str {
    if is_error {
        "Tool error"
    } else {
        "Tool result"
    }
}

pub(super) fn call_view(
    cx: &Cx,
    block: &ContentBlock,
    position: Option<Position>,
    pairs: &Pairs<'_>,
) -> Result<BoxView<'static>> {
    let ContentBlock::ToolCall {
        name,
        id,
        arguments,
        executor,
        ..
    } = block
    else {
        unreachable!("render a tool call")
    };
    let name = name.clone();
    let id = id.to_string();
    let provider = *executor == ToolExecutor::Provider;
    let preview = argument_preview(arguments.as_str());
    let arguments = if arguments.is_text() {
        arguments.to_string()
    } else {
        arguments
            .value()
            .ok()
            .and_then(|value| serde_json::to_string_pretty(&value).ok())
            .unwrap_or_else(|| arguments.to_string())
    };
    let results = position
        .and_then(|position| pairs.results_for_call.get(&position))
        .map_or(&[][..], Vec::as_slice);
    let mut rendered = Vec::with_capacity(results.len());
    for result in results {
        let (offset, index) = result.position;
        let moved = pairs.message_moved(offset);
        let source = position
            .filter(|(message, _)| !moved && *message != offset)
            .map(|_| format!("#{}", message_anchor(offset)));
        let alias = (moved && index == 0).then(|| (offset, pairs.message_count - offset + 1));
        rendered.push(result_view(
            cx,
            None,
            result.body,
            result.is_error,
            source,
            alias,
        )?);
    }
    let is_error = results.iter().any(|result| result.is_error);
    let target = position.map(anchor);
    let cx = cx.clone();
    Ok(view! {
        <div class="tool-block" if let Some(target) = target { id=(target) tabindex="-1" }
            if is_error { data-error="true" }>
            <details class="tool-arguments">
                <summary aria-label=(format!("Arguments for {name}"))>
                    <code class="tool-name">(name)</code>
                    if provider { <span class="tool-provider">"Provider"</span> }
                    <code class="tool-argument-preview">(preview)</code>
                    <span class="tool-argument-label">"Arguments"</span>
                </summary>
                <p class="tool-id">"Call ID " <code>(id)</code></p>
                <pre class="payload" role="region" tabindex="0" aria-label="Tool arguments">(arguments)</pre>
            </details>
            for result in rendered { (result) }
        </div>
    }
    .boxed())
}

pub(super) fn result_view(
    cx: &Cx,
    standalone: Option<(Option<&str>, &str)>,
    body: &[ContentBlock],
    is_error: bool,
    source: Option<String>,
    alias: Option<(usize, usize)>,
) -> Result<BoxView<'static>> {
    let blocks = body
        .iter()
        .map(|block| output_block(cx, block))
        .collect::<Result<Vec<_>>>()?;
    let standalone = standalone.map(|(name, id)| (name.map(str::to_owned), id.to_owned()));
    let cx = cx.clone();
    Ok(view! {
        <div class=(if standalone.is_some() { "tool-block tool-result" } else { "tool-result" })
            if let Some((offset, _)) = alias { id=(message_anchor(offset)) tabindex="-1" }
            if is_error { data-error="true" }>
            <div class="tool-heading" if let Some((_, number)) = alias { id=(format!("message-{number}")) }>
                <span class="tool-label">(result_label(is_error))</span>
                if let Some((name, id)) = standalone {
                    if let Some(name) = name { <code>(name)</code> }
                    <span class="tool-id">"Call ID " <code>(id)</code></span>
                }
                if let Some(source) = source {
                    <a class="tool-source" href=(source)>"Result message ↓"</a>
                }
            </div>
            <div class="tool-result-body">
                if blocks.is_empty() { <p class="section-meta">"Empty result"</p> }
                for block in blocks { (block) }
            </div>
        </div>
    }
    .boxed())
}

fn output_block(cx: &Cx, block: &ContentBlock) -> Result<BoxView<'static>> {
    Ok(match block {
        ContentBlock::Text { text, .. } => {
            expandable_output(cx, text).unwrap_or_else(|| content::text_view(cx, text))
        }
        ContentBlock::Json { value, .. } => {
            let text = serde_json::to_string_pretty(value)?;
            expandable_output(cx, &text).unwrap_or_else(|| {
                let cx = cx.clone();
                view! { <pre class="tool-output-text" role="region" tabindex="0" aria-label="Tool output"><code>(text)</code></pre> }.boxed()
            })
        }
        _ => return content::block_view(cx, block),
    })
}

fn expandable_output(cx: &Cx, text: &str) -> Option<BoxView<'static>> {
    let (preview, remaining) = text.split_at(preview_boundary(text));
    if remaining.is_empty() {
        return None;
    }
    let lines = text.lines().count();
    let preview = preview.trim_end_matches(['\r', '\n']).to_owned();
    let text = text.to_owned();
    let cx = cx.clone();
    Some(
        view! {
            <div class="tool-output-panel">
                <details class="tool-output">
                    <summary class="tool-output-toggle">
                        <span class="tool-output-more">"Show full output"</span>
                        <span class="tool-output-less">"Show less"</span>
                        if lines > 1 {
                            <span class="tool-output-count">(lines) " lines"</span>
                        }
                    </summary>
                    <pre class="tool-output-text" role="region" tabindex="0" aria-label="Tool output"><code>(text)</code></pre>
                    <button class="tool-output-collapse" type="button" hidden="hidden">"Show less"</button>
                </details>
                <div class="tool-output-preview"><code>(preview)</code></div>
            </div>
        }
        .boxed(),
    )
}

fn argument_preview(arguments: &str) -> String {
    let line = arguments
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or_default()
        .trim();
    let mut chars = line.chars();
    let mut preview: String = chars.by_ref().take(160).collect();
    if chars.next().is_some() || arguments.lines().count() > 1 {
        preview.push('…');
    }
    preview
}

fn preview_boundary(text: &str) -> usize {
    const LINES: usize = 6;
    const BYTES: usize = 600;
    let end = text.floor_char_boundary(text.len().min(BYTES));
    let (mut prefix, rest) = text.split_at(end);
    if rest.starts_with('\n') {
        prefix = prefix.strip_suffix('\r').unwrap_or(prefix);
    }
    if let Some((index, _)) = prefix.match_indices('\n').nth(LINES - 1) {
        return index + 1;
    }
    if rest.is_empty() {
        return prefix.len();
    }
    prefix.rfind('\n').map_or(prefix.len(), |index| index + 1)
}
