use std::{borrow::Cow, collections::HashMap};

use futures_util::TryStreamExt as _;
use http::header;
use http_body_util::StreamBody;
use hyper::body::Frame;
use mpx_graph::{
    CallOutcome, CallRecord, Compaction, Locator, Thread, ThreadCall, snapshot::Snapshot,
};
use mpx_protocol::{Message, Role};
use mpx_store::{ConversationKey, Error, RequestQuery, RequestSummary};
use serde::Deserialize;
use tokio_util::io::ReaderStream;
use topcoat::{
    Result,
    context::{Cx, context},
    router::{Body, error::not_found, page, route},
    view::{BoxView, View, ViewExt, view},
};

use super::detail::detail_heading;
use super::{TRANSCRIPT_SCRIPT, Viewer, compact_duration, document, identifier, query, url};
use crate::trace::projection_offset;
use crate::{
    OWNER,
    trace::{AtifSession, AtifV2Session, atif_output, finish_atif_output},
};

mod content;
mod model;
mod selection;
mod subagents;
#[cfg(test)]
mod tests;
mod tools;

#[derive(Debug, Deserialize)]
struct TranscriptQuery {
    id: String,
    branch: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConversationQuery {
    id: String,
    branch: Option<String>,
}

enum TranscriptPage {
    Conversation(Vec<subagents::Entry>),
    Model(Option<String>),
}

#[page("/transcript")]
pub(super) async fn transcript(cx: &Cx) -> Result<impl View> {
    let TranscriptQuery { id, branch } = query(cx)?;
    let selected = branch.unwrap_or_else(|| id.clone());
    identifier(&selected)?;
    identifier(&id)?;
    let viewer = context::<Viewer>(cx);
    let request = viewer
        .store
        .gateway_request(OWNER, &id)
        .await?
        .ok_or_else(not_found)?;
    let snapshot = if let Some(key) = &request.conversation {
        let snapshot = viewer.conversation(key).await?;
        snapshot
            .transcript
            .snapshot()
            .call_path(&selected)
            .is_some()
            .then_some(snapshot)
    } else {
        None
    };
    if snapshot.is_none() && selected != id {
        return Err(not_found().into());
    }
    let thread = snapshot
        .as_ref()
        .map(|snapshot| -> mpx_store::Result<_> {
            let thread = snapshot
                .transcript
                .thread(&selected)
                .ok_or(Error::Invalid("missing transcript call"))?;
            Ok((snapshot.transcript.snapshot(), thread))
        })
        .transpose()?;
    let notice = thread.is_none().then(|| {
        request.transcript_omission.map_or_else(
            || "No MPX transcript was captured.".to_owned(),
            |reason| format!("Transcript omitted ({reason})."),
        )
    });
    let selected_timing =
        (selected == id).then_some((request.event.started_at, request.event.duration_ns));
    let transcript = transcript_view(
        cx,
        &selected,
        thread,
        selected_timing,
        &[],
        TranscriptPage::Model(notice),
    )?;
    Ok(document(
        cx,
        "MPX transcript",
        Some(TRANSCRIPT_SCRIPT),
        view! {
            (detail_heading(cx, "MPX transcript", &id, &selected).boxed())
            (transcript.boxed())
        },
    ))
}

#[page("/conversation")]
pub(super) async fn conversation_page(cx: &Cx) -> Result<impl View> {
    let ConversationQuery { id, branch } = query(cx)?;
    identifier(&id)?;
    if let Some(branch) = &branch {
        identifier(branch)?;
    }
    let key = ConversationKey {
        owner: OWNER.to_owned(),
        conversation: id,
    };
    let viewer = context::<Viewer>(cx);
    let store = &viewer.store;
    let (snapshot, timings) = tokio::try_join!(
        viewer.conversation(&key),
        store.request_summaries(
            OWNER,
            RequestQuery {
                conversation: Some(key.clone()),
                limit: 1_000,
                ..RequestQuery::default()
            },
        ),
    )?;
    let trajectory = &snapshot.transcript;
    let primary = selection::primary(trajectory).ok_or_else(not_found)?;
    let thread = match branch {
        Some(branch) => trajectory.thread(&branch).ok_or_else(not_found)?,
        None => primary,
    };
    let selected = thread.tip();
    let transcripts = subagents::entries(&key, trajectory, primary, thread);
    let title = subagents::active_label(&transcripts).to_owned();
    let selected_timing = timings
        .iter()
        .find(|row| row.request_id == selected)
        .map(|row| (row.started_at, row.duration_ns));
    let details = transcript_view(
        cx,
        selected,
        Some((trajectory.snapshot(), thread)),
        selected_timing,
        &timings,
        TranscriptPage::Conversation(transcripts),
    )?;
    let session = url("/session", [("id", key.conversation.as_str())]);
    let atif = url("/conversation/atif", [("id", key.conversation.as_str())]);
    Ok(document(
        cx,
        title.clone(),
        Some(TRANSCRIPT_SCRIPT),
        view! {
            <header class="page-heading">
                <div class="min-w-0">
                    <a href=(session) class="back-link">"← Session"</a>
                    <h1 class="page-title wrap-anywhere">(title)</h1>
                    <p class="page-identifier">(key.conversation)</p>
                </div>
                <div class="heading-actions">
                    <a class="button" href=(atif)>"Download session ATIF"</a>
                </div>
            </header>
            (details.boxed())
        },
    ))
}

#[derive(Debug, Deserialize)]
struct AtifQuery {
    id: String,
    #[serde(default)]
    format: Option<String>,
}

#[route(GET "/conversation/atif")]
pub(super) async fn download_atif(cx: &Cx) -> Result<([(header::HeaderName, String); 3], Body)> {
    let AtifQuery { id, format } = query(cx)?;
    identifier(&id)?;
    if matches!(
        format.as_deref(),
        Some("v2" | "atif-v2" | "atif-v2.0" | "v2-archive" | "v2-events")
    ) {
        let archive = format.as_deref() == Some("v2-archive");
        let events_only = format.as_deref() == Some("v2-events");
        let session = AtifV2Session::load(&context::<Viewer>(cx).store, &id)
            .await?
            .ok_or_else(not_found)?;
        let (file, size) = tokio::task::spawn_blocking(move || -> mpx_store::Result<_> {
            let input = [session.as_input()];
            let mut staged = atif_output()?;
            if events_only {
                let doc = mpx_atif::v2::project_session_events(
                    &input,
                    &mpx_atif::v2::EventsOptions::default(),
                )
                .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
                mpx_atif::v2::write_events_jsonl(&doc, &mut staged)
                    .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
            } else {
                let options = mpx_atif::v2::ProjectOptions::builder()
                    .truncation(mpx_atif::v2::TruncationConfig {
                        offload_blobs: archive,
                        ..mpx_atif::v2::TruncationConfig::default()
                    })
                    .build();
                let (doc, blobs) = mpx_atif::v2::project_sessions(&input, &options)
                    .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
                if archive {
                    let events = mpx_atif::v2::project_session_events(
                        &input,
                        &mpx_atif::v2::EventsOptions::default(),
                    )
                    .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
                    mpx_atif::v2::write_archive_tar_zst(&doc, &blobs, Some(&events), &mut staged)
                        .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
                } else {
                    mpx_atif::v2::write_trajectories_jsonl(&doc, &mut staged)
                        .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
                }
            }
            let file = finish_atif_output(staged)?;
            let size = file.metadata()?.len();
            Ok((file, size))
        })
        .await??;
        let (content_type, filename) = if archive {
            ("application/zstd", "session.atif.tar.zst")
        } else if events_only {
            ("application/jsonl", "session.atif-e.jsonl")
        } else {
            ("application/jsonl", "session.atif.jsonl")
        };
        let chunks = ReaderStream::new(tokio::fs::File::from_std(file)).map_ok(Frame::data);
        return Ok((
            [
                (header::CONTENT_TYPE, content_type.to_owned()),
                (header::CONTENT_LENGTH, size.to_string()),
                (
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"{filename}\""),
                ),
            ],
            Body::new(StreamBody::new(chunks)),
        ));
    }
    let session = AtifSession::load(&context::<Viewer>(cx).store, &id)
        .await?
        .ok_or_else(not_found)?;
    let (file, size, documents) = tokio::task::spawn_blocking(move || -> mpx_store::Result<_> {
        let mut staged = atif_output()?;
        let documents = session.write_jsonl(&mut staged)?;
        let file = finish_atif_output(staged)?;
        let size = file.metadata()?.len();
        Ok((file, size, documents))
    })
    .await??;
    let extension = if documents == 1 { "json" } else { "jsonl" };
    let chunks = ReaderStream::new(tokio::fs::File::from_std(file)).map_ok(Frame::data);
    Ok((
        [
            (header::CONTENT_TYPE, format!("application/{extension}")),
            (header::CONTENT_LENGTH, size.to_string()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"session.atif.{extension}\""),
            ),
        ],
        Body::new(StreamBody::new(chunks)),
    ))
}

struct TranscriptMessage<'a> {
    message: Cow<'a, Message>,
    reply_from: Option<&'a str>,
    compaction: Option<&'a Compaction>,
}

fn transcript_view(
    cx: &Cx,
    selected: &str,
    thread: Option<(&Snapshot, Thread<'_>)>,
    selected_timing: Option<(u64, u64)>,
    timings: &[RequestSummary],
    page: TranscriptPage,
) -> Result<impl View + use<>> {
    let (details, model) = if let Some((snapshot, thread)) = thread {
        let path = snapshot
            .call_path(selected)
            .ok_or(Error::Invalid("missing selected call"))?;
        let call = &path.envelope;
        let messages = transcript_messages(thread.calls(), call)?;
        let tools = content::tools_view(cx, &call.request.tools)?;
        let timing = branch_timing(&messages, timings, selected_timing);
        let response = display_response(&call.outcome);
        let response_model = response
            .map(|response| response.model.as_str())
            .filter(|model| !model.is_empty());
        let labels = thread
            .labels()
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let pairs = tools::Pairs::new(
            messages
                .iter()
                .enumerate()
                .map(|(index, node)| {
                    (
                        messages.len() - index,
                        node.message.content.as_slice(),
                        node.compaction.is_some(),
                    )
                })
                .chain(response.map(|response| (0, response.content.as_slice(), false))),
        );
        let mut rendered = rendered_messages(cx, &messages, &pairs, &timing)?;
        let external = thread.external_parent().map(str::to_owned);
        if let Some(response) = response {
            rendered.push(content::message_view(
                cx,
                (messages.len(), 0),
                &Role::Assistant.into(),
                timing.outcome.map(elapsed_time),
                content::message_blocks(cx, &response.content, 0, &pairs)?,
            ));
        }
        let model = matches!(page, TranscriptPage::Model(_))
            .then(|| model::details(cx, path, timing.duration.map(compact_duration)));
        let details = message_list(
            cx,
            response_model,
            labels,
            rendered,
            external,
            response.is_some(),
            tools,
        );
        (Some(details), model)
    } else {
        (None, None)
    };
    Ok(conversation_layout(
        cx,
        page,
        details.map(ViewExt::boxed),
        model.map(ViewExt::boxed),
    ))
}

fn transcript_messages<'a>(
    calls: Vec<ThreadCall<'a>>,
    selected: &CallRecord,
) -> mpx_store::Result<Vec<TranscriptMessage<'a>>> {
    let mut messages = Vec::new();
    for entry in calls {
        messages.extend(
            entry
                .submitted(projection_offset(&entry))?
                .into_iter()
                .enumerate()
                .map(|(index, node)| TranscriptMessage {
                    message: Cow::Borrowed(&node.message),
                    reply_from: None,
                    compaction: entry.compaction.filter(|_| index == 0),
                }),
        );
        if entry.id != selected.id
            && let Some(message) = entry.record().outcome.reply()
        {
            messages.push(TranscriptMessage {
                message,
                reply_from: Some(entry.id),
                compaction: None,
            });
        }
    }
    Ok(messages)
}

fn rendered_messages(
    cx: &Cx,
    messages: &[TranscriptMessage<'_>],
    pairs: &tools::Pairs<'_>,
    timing: &BranchTiming,
) -> Result<Vec<BoxView<'static>>> {
    let render = |index: usize, node: &TranscriptMessage<'_>| -> Result<_> {
        let offset = messages.len() - index;
        let elapsed = timing.replies.get(&index).copied().map(elapsed_time);
        let blocks = content::message_blocks(cx, &node.message.content, offset, pairs)?;
        Ok(blocks.map(|blocks| {
            content::message_view(
                cx,
                (index, offset),
                &content::message_role(&node.message),
                elapsed,
                Some(blocks),
            )
        }))
    };
    let mut rendered = Vec::with_capacity(messages.len() + 1);
    let mut next = 0;
    for (index, node) in messages.iter().enumerate() {
        if index < next {
            continue;
        }
        if let Some(compaction) = node.compaction {
            let Locator::Input { message, .. } = compaction.summary else {
                return Err(Error::Invalid("compaction summary is not a submitted message").into());
            };
            let (Some(summary), Some(end)) = (
                index.checked_add(message),
                index.checked_add(compaction.context_end),
            ) else {
                return Err(Error::Invalid("compaction context out of range").into());
            };
            if summary > end || end >= messages.len() {
                return Err(Error::Invalid("compaction context out of range").into());
            }
            let offset = messages.len() - summary;
            let retained = (index..=end)
                .filter(|&index| {
                    index != summary
                        && !pairs.message_moved(messages.len() - index)
                        && !messages[index].message.content.is_empty()
                })
                .filter_map(|index| render(index, &messages[index]).transpose())
                .collect::<Result<Vec<_>>>()?;
            rendered.push(compaction_view(
                cx,
                (summary, offset),
                compaction,
                content::message_blocks(cx, &messages[summary].message.content, offset, pairs)?,
                retained,
            ));
            next = end + 1;
        } else if !pairs.message_moved(messages.len() - index) && !node.message.content.is_empty() {
            rendered.extend(render(index, node)?);
        }
    }
    Ok(rendered)
}

fn compaction_view(
    cx: &Cx,
    (index, offset): (usize, usize),
    compaction: &Compaction,
    summary: Option<BoxView<'static>>,
    retained: Vec<BoxView<'static>>,
) -> BoxView<'static> {
    let resume = url("/request", [("id", compaction.summary.call_id())]);
    let summarizer = compaction
        .source
        .as_ref()
        .map(|source| url("/request", [("id", source.call_id())]));
    let cx = cx.clone();
    view! {
        <details id=(format!("input-{offset}")) class="message scroll-mt-17 lg:scroll-mt-5" data-context="true" tabindex="-1">
            <summary id=(format!("message-{}", index + 1)) class="message-header scroll-mt-17 lg:scroll-mt-5">
                <span class="message-role">"Context compacted"</span>
            </summary>
            <div class="flex flex-wrap gap-x-4 gap-y-1 text-sm">
                if let Some(summarizer) = summarizer {
                    <a class="trace-link" href=(summarizer)>"Summarizer request"</a>
                } else {
                    <span class="text-muted">"Summary source unavailable"</span>
                }
                <a class="trace-link" href=(resume)>"First resumed request"</a>
            </div>
            if let Some(summary) = summary { (summary) }
            if !retained.is_empty() {
                <details class="disclosure">
                    <summary>"Retained context"</summary>
                    <div class="disclosure-body space-y-2">
                        for message in retained { (message) }
                    </div>
                </details>
            }
        </details>
    }.boxed()
}

fn conversation_layout(
    cx: &Cx,
    page: TranscriptPage,
    details: Option<BoxView<'static>>,
    model: Option<BoxView<'static>>,
) -> impl View + use<> {
    let (transcripts, notice) = match page {
        TranscriptPage::Conversation(transcripts) => (transcripts, None),
        TranscriptPage::Model(notice) => (Vec::new(), notice),
    };
    let transcript_body = {
        let cx = cx.clone();
        view! {
            if let Some(notice) = notice {
                <p class="notice">(notice)</p>
            }
            if let Some(details) = details {
                (details)
            }
            if let Some(model) = model {
                (model)
            }
        }
        .boxed()
    };
    let cx = cx.clone();
    view! {
        if transcripts.len() > 1 || transcripts.first().is_some_and(subagents::Entry::has_children) {
            <div class="conversation-layout">
                <aside class="conversation-sidebar" aria-label="Conversation navigation">
                    (subagents::navigation(cx, transcripts).boxed())
                </aside>
                <div class="transcript-reading">(transcript_body)</div>
            </div>
        } else {
            <div class="transcript-reading transcript-single">
                (transcript_body)
            </div>
        }
    }
}

fn message_list(
    cx: &Cx,
    model: Option<&str>,
    labels: Vec<(String, String)>,
    messages: Vec<BoxView<'static>>,
    external: Option<String>,
    has_reply: bool,
    tools: Option<BoxView<'static>>,
) -> impl View + use<> {
    let model = model.map(str::to_owned);
    let message_count = messages.len();
    let cx = cx.clone();
    view! {
        <section id="conversation-messages" class="panel scroll-mt-17 lg:scroll-mt-5" tabindex="-1">
            <header class="transcript-header" if !has_reply { id="conversation-outcome" }>
                <h2 class="section-title">"Messages"</h2>
                <p class="section-meta wrap-anywhere">
                    (message_count) (if message_count == 1 { " message" } else { " messages" })
                    if let Some(model) = model {
                        " · " (model)
                    }
                </p>
                if !labels.is_empty() {
                    <div class="thread-label-group">
                        <h3 class="field-label">"Thread labels"</h3>
                        <dl class="thread-labels" data-thread-labels="true">
                            for (key, value) in labels {
                                <div class="thread-label">
                                    <dt class="thread-label-key">(key)</dt>
                                    <dd class="thread-label-value">(value)</dd>
                                </div>
                            }
                        </dl>
                    </div>
                }
            </header>
            <div class="transcript-body">
                if let Some(external) = external {
                    <p class="notice wrap-anywhere">"Earlier history is unavailable for response " <code>(external)</code>"."</p>
                }
                if let Some(tools) = tools { (tools) }
                for message in messages { (message) }
            </div>
        </section>
    }
}

const fn display_response(outcome: &CallOutcome) -> Option<&mpx_protocol::ModelResponse> {
    match outcome {
        CallOutcome::Complete { response, .. } => Some(response),
        CallOutcome::Interrupted { partial, .. } => partial.as_ref(),
        _ => None,
    }
}

struct BranchTiming {
    replies: HashMap<usize, u64>,
    outcome: Option<u64>,
    duration: Option<u64>,
}

fn branch_timing(
    messages: &[TranscriptMessage<'_>],
    timings: &[RequestSummary],
    selected: Option<(u64, u64)>,
) -> BranchTiming {
    let selected_start = selected.filter(|(started_at, _)| *started_at != 0);
    let mut origin = selected_start.map(|(started_at, _)| started_at);
    let mut replies = HashMap::new();
    if !timings.is_empty() {
        let requests: HashMap<_, _> = timings
            .iter()
            .map(|row| (row.request_id.as_str(), row))
            .collect();
        for (index, message) in messages.iter().enumerate() {
            if let Some(row) = message
                .reply_from
                .and_then(|id| requests.get(id))
                .filter(|row| row.started_at != 0)
            {
                origin = Some(origin.map_or(row.started_at, |start| start.min(row.started_at)));
                replies.insert(index, row.started_at.saturating_add(row.duration_ns));
            }
        }
    }
    let outcome = origin
        .zip(selected_start)
        .map(|(start, (started_at, duration))| (started_at - start).saturating_add(duration));
    if let Some(start) = origin {
        for end in replies.values_mut() {
            *end -= start;
        }
    }
    BranchTiming {
        replies,
        outcome,
        duration: selected.map(|(_, duration)| duration),
    }
}

fn elapsed_time(nanos: u64) -> String {
    format!("+{}", compact_duration(nanos))
}

pub(super) fn conversation_url(key: &ConversationKey, branch: Option<&str>) -> String {
    url(
        "/conversation",
        std::iter::once(("id", key.conversation.as_str())).chain(branch.map(|id| ("branch", id))),
    )
}
