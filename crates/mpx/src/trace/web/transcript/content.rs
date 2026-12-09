use std::{borrow::Cow, collections::HashSet};

use mpx_protocol::{ContentBlock, ImageDetail, MediaSource, Message, Role, SearchResult, Tool};
use topcoat::{
    Result,
    context::Cx,
    view::{BoxView, View, ViewExt, view},
};

use super::tools;

pub(super) fn role_name(role: &Role) -> Cow<'static, str> {
    match role {
        Role::System => Cow::Borrowed("System"),
        Role::Developer => Cow::Borrowed("Developer"),
        Role::User => Cow::Borrowed("User"),
        Role::Assistant => Cow::Borrowed("Assistant"),
        Role::Tool => Cow::Borrowed("Tool"),
        Role::Other(role) => Cow::Owned(role.clone()),
        _ => Cow::Borrowed("Message"),
    }
}

pub(super) fn message_role(message: &Message) -> Role {
    let [ContentBlock::Native { json, .. }] = message.content.as_slice() else {
        return message.role.clone();
    };
    json.get("role")
        .and_then(serde_json::Value::as_str)
        .map_or_else(|| message.role.clone(), Role::from)
}

pub(super) fn tools_view(cx: &Cx, tools: &[Tool]) -> Result<Option<BoxView<'static>>> {
    let mut views = Vec::new();
    let mut seen = HashSet::new();
    for tool in tools {
        let tool = ToolView::new(tool)?;
        if seen.insert(tool.payload.clone()) {
            views.push(tool);
        }
    }
    if views.is_empty() {
        return Ok(None);
    }
    let cx = cx.clone();
    Ok(Some(
        view! {
            <details class="disclosure">
                <summary>"Tool definitions (" (views.len()) ")"</summary>
                <div class="disclosure-body space-y-2">
                    for tool in views { (tool.into_view(cx).boxed()) }
                </div>
            </details>
        }
        .boxed(),
    ))
}

struct ToolView {
    name: String,
    description: Option<String>,
    payload: String,
}

impl ToolView {
    fn new(tool: &Tool) -> Result<Self> {
        let value = serde_json::to_value(tool)?;
        let name = tool
            .name()
            .or_else(|| value["type"].as_str())
            .unwrap_or("Unnamed tool")
            .to_owned();
        Ok(Self {
            name,
            description: value
                .get("description")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
            payload: serde_json::to_string_pretty(&value)?,
        })
    }

    fn into_view(self, cx: &Cx) -> impl View + use<> {
        let name = self.name;
        let description = self.description;
        let payload = self.payload;
        let cx = cx.clone();
        view! {
            <details class="tool-arguments">
                <summary><code class="tool-name">(name)</code><span class="tool-argument-label">"Definition"</span></summary>
                if let Some(description) = description {
                    <div class="disclosure-body">(text_view(cx, &description))</div>
                }
                <pre class="payload" role="region" tabindex="0" aria-label="Tool definition">(payload)</pre>
            </details>
        }
    }
}

pub(super) fn message_view(
    cx: &Cx,
    (index, offset): (usize, usize),
    role: &Role,
    elapsed: Option<String>,
    content: BoxView<'static>,
) -> BoxView<'static> {
    let is_context = matches!(role, Role::System | Role::Developer);
    let role = role_name(role);
    let timing = {
        let cx = cx.clone();
        view! {
            if let Some(elapsed) = elapsed {
                <span class="message-time" title="Elapsed since the first timed request in this branch">(elapsed)</span>
            }
        }
        .boxed()
    };
    let cx = cx.clone();
    view! {
        if offset == 0 {
            <details id="conversation-reply" class="message scroll-mt-17 lg:scroll-mt-5"
                data-role=(role.clone()) open="open" tabindex="-1">
                <summary id="conversation-outcome" class="message-header scroll-mt-17 lg:scroll-mt-5">
                    <span class="message-role">(role)</span>
                    (timing)
                </summary>
                (content)
            </details>
        } else {
            <article id=(format!("input-{offset}")) class="message scroll-mt-17 lg:scroll-mt-5" data-role=(role.clone())
                tabindex="-1" if is_context { data-context="true" }>
                <header id=(format!("message-{}", index + 1)) class="message-header scroll-mt-17 lg:scroll-mt-5">
                    <h3 class="message-role">(role)</h3>
                    (timing)
                </header>
                (content)
            </article>
        }
    }
    .boxed()
}

pub(super) fn message_blocks(
    cx: &Cx,
    blocks: &[ContentBlock],
    offset: usize,
    pairs: &tools::Pairs<'_>,
) -> Result<BoxView<'static>> {
    let mut rendered = Vec::with_capacity(blocks.len());
    let mut index = 0;
    while let Some(block) = blocks.get(index) {
        let position = (offset, index);
        if pairs.is_paired_result(position) {
            index += 1;
            continue;
        }
        match block {
            ContentBlock::Text { .. } => {
                let mut end = index + 1;
                while let Some(ContentBlock::Text { .. }) = blocks.get(end) {
                    end += 1;
                }
                let text = blocks[index..end]
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if !text.is_empty() {
                    rendered.push(message_text(cx, text, offset));
                }
                index = end;
                continue;
            }
            ContentBlock::ToolCall { .. } => {
                rendered.push(tools::call_view(cx, block, Some(position), pairs)?);
            }
            _ => rendered.push(block_view(cx, block)?),
        }
        index += 1;
    }
    let cx = cx.clone();
    Ok(view! { for block in rendered { (block) } }.boxed())
}

fn message_text(cx: &Cx, text: String, offset: usize) -> BoxView<'static> {
    let expandable = text.encode_utf16().nth(320).is_some() || text.split('\n').nth(3).is_some();
    let id = format!("message-text-{offset}");
    let spans = inline_code_spans(&text);
    let cx = cx.clone();
    view! {
        <div class="message-text">
            <div class="plain-text" if expandable { id=(id.clone()) }>
                for (span, code) in spans {
                    if code {
                        <code>(&text[span])</code>
                    } else {
                        (&text[span])
                    }
                }
            </div>
            if expandable {
                <button class="message-text-toggle" type="button" aria-controls=(id) hidden="hidden">
                    "Show more"
                </button>
            }
        </div>
    }
    .boxed()
}

fn inline_code_spans(text: &str) -> Vec<(std::ops::Range<usize>, bool)> {
    let mut spans = Vec::new();
    let mut written = 0;
    let mut backticks = text.match_indices('`').peekable();
    while let Some((start, _)) = backticks.next() {
        let Some(&(end, _)) = backticks.peek() else {
            break;
        };
        let body = start + 1..end;
        if !body.is_empty() && !text[body.clone()].contains('\n') {
            spans.push((written..start, false));
            spans.push((body, true));
            backticks.next();
            written = end + 1;
        }
    }
    spans.push((written..text.len(), false));
    spans
}

pub(super) fn blocks(cx: &Cx, content: &[ContentBlock]) -> Result<BoxView<'static>> {
    let rendered = content
        .iter()
        .map(|block| block_view(cx, block))
        .collect::<Result<Vec<_>>>()?;
    let cx = cx.clone();
    Ok(view! { for block in rendered { (block) } }.boxed())
}

pub(super) fn block_view(cx: &Cx, block: &ContentBlock) -> Result<BoxView<'static>> {
    let cx = cx.clone();
    match block {
        ContentBlock::Text { text, .. } => Ok(text_view(&cx, text)),
        ContentBlock::ToolCall { .. } => {
            tools::call_view(&cx, block, None, &tools::Pairs::default())
        }
        ContentBlock::ToolResult {
            name,
            call_id,
            content,
            is_error,
            ..
        } => tools::result_view(
            &cx,
            Some((name.as_deref(), call_id.as_str())),
            content,
            *is_error,
        ),
        ContentBlock::Json { value, .. } => {
            let json = serde_json::to_string_pretty(value)?;
            Ok(view! {
                <details class="disclosure">
                    <summary>"JSON"</summary>
                    <pre class="payload" role="region" tabindex="0" aria-label="JSON content">(json)</pre>
                </details>
            }
            .boxed())
        }
        ContentBlock::Native { protocol, json, .. } => {
            let json = serde_json::to_string_pretty(json)?;
            let protocol = protocol.as_str();
            Ok(view! {
                <details class="disclosure">
                    <summary>"Native (" (protocol) ")"</summary>
                    <pre class="payload" role="region" tabindex="0" aria-label="Native content">(json)</pre>
                </details>
            }
            .boxed())
        }
        ContentBlock::Reasoning {
            text,
            summary,
            redacted,
            ..
        } => {
            let text = (!text.trim().is_empty()).then(|| text_view(&cx, text));
            let summary = summary
                .iter()
                .filter(|part| !part.trim().is_empty())
                .map(|part| text_view(&cx, part))
                .collect::<Vec<_>>();
            if text.is_none() && summary.is_empty() {
                let notice = if *redacted {
                    "Reasoning redacted by the provider"
                } else {
                    "Reasoning content unavailable"
                };
                return Ok(view! { <p class="notice">(notice)</p> }.boxed());
            }
            Ok(view! {
                <details class="disclosure">
                    <summary>"Reasoning"</summary>
                    <div class="disclosure-body">
                        if let Some(text) = text { (text) }
                        for part in summary { (part) }
                    </div>
                </details>
            }
            .boxed())
        }
        ContentBlock::Refusal { text, .. } => {
            let body = text_view(&cx, text);
            Ok(view! { <div class="notice">(body)</div> }.boxed())
        }
        ContentBlock::Image { source, detail, .. } => Ok(media_view(
            &cx,
            "Image",
            source,
            None,
            detail.map(ImageDetail::as_str),
        )),
        ContentBlock::File {
            source, filename, ..
        } => Ok(media_view(&cx, "File", source, filename.as_deref(), None)),
        ContentBlock::Audio { source, .. } => Ok(media_view(&cx, "Audio", source, None, None)),
        ContentBlock::WebSearchResult { query, results, .. } => {
            Ok(search_view(&cx, query.as_deref(), results))
        }
        _ => {
            let kind = block.kind();
            Ok(view! { <p class="notice">"Unsupported content (" (kind) ")"</p> }.boxed())
        }
    }
}

fn search_view(cx: &Cx, query: Option<&str>, results: &[SearchResult]) -> BoxView<'static> {
    let query = query.map(str::to_owned);
    let cx = cx.clone();
    let results = results
        .iter()
        .map(|result| {
            (
                result.title.clone(),
                result.url.clone(),
                result.text.as_deref().map(|text| text_view(&cx, text)),
            )
        })
        .collect::<Vec<_>>();
    view! {
        <details class="disclosure">
            <summary>"Web search results (" (results.len()) ")"</summary>
            <div class="disclosure-body">
                if let Some(query) = query {
                    <p class="plain-text"><strong>"Query "</strong>(query)</p>
                }
                if !results.is_empty() {
                    <ul class="space-y-3">
                        for (title, url, text) in results {
                            <li>
                                if let Some(title) = title { <p class="plain-text font-medium">(title)</p> }
                                if let Some(url) = url { <p class="section-meta wrap-anywhere">(url)</p> }
                                if let Some(text) = text { (text) }
                            </li>
                        }
                    </ul>
                }
            </div>
        </details>
    }.boxed()
}

fn media_view(
    cx: &Cx,
    label: &'static str,
    source: &MediaSource,
    filename: Option<&str>,
    detail: Option<&'static str>,
) -> BoxView<'static> {
    let (kind, reference, media_type) = match source {
        MediaSource::Url { url, media_type } => ("URL", Some(url.clone()), media_type.clone()),
        MediaSource::Base64 { media_type, .. } => ("Inline", None, Some(media_type.clone())),
        MediaSource::File {
            file_id,
            media_type,
            ..
        } => ("Provider file", Some(file_id.clone()), media_type.clone()),
        _ => ("Unknown source", None, None),
    };
    let filename = filename.map(str::to_owned);
    let cx = cx.clone();
    view! {
        <div class="notice wrap-anywhere">
            <p>
                <strong>(label)</strong>
                if let Some(filename) = filename { " · " (filename) }
                if let Some(media_type) = media_type { " · " (media_type) }
                if let Some(detail) = detail { " · " (detail) " detail" }
            </p>
            <p class="section-meta">
                (kind)
                if let Some(reference) = reference { " " <code>(reference)</code> }
            </p>
        </div>
    }
    .boxed()
}

pub(super) fn text_view(cx: &Cx, text: &str) -> BoxView<'static> {
    let cx = cx.clone();
    let text = text.to_owned();
    view! { <div class="plain-text">(text)</div> }.boxed()
}
