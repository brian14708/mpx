use std::collections::HashMap;

use futures_util::TryStreamExt as _;
use http::header;
use http_body_util::StreamBody;
use hyper::body::Frame;
use mpx_protocol::Role;
use mpx_store::{
    CallOutcome, Conversation, ConversationKey, Error, ReadLimits, RequestQuery, RequestSummary,
    StoreBackend as _, agents,
    conversation::{ConversationGraph, History, MessageId},
};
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
use crate::{
    OWNER,
    trace::{AtifSession, atif_output, finish_atif_output},
};

mod content;
mod normalized;
mod subagents;
mod tools;

const ATIF_FILENAME: &str = "session.atif.jsonl";
const TRANSCRIPT_LIMITS: ReadLimits = ReadLimits {
    rows: usize::MAX,
    bytes: usize::MAX,
};

#[derive(Debug, Deserialize)]
struct TranscriptQuery {
    id: String,
    call: Option<String>,
}

enum TranscriptPage {
    Conversation(Vec<subagents::Entry>),
    Normalized(Option<String>),
}

#[page("/transcript")]
pub(super) async fn transcript(cx: &Cx) -> Result<impl View> {
    let TranscriptQuery { id, call } = query(cx)?;
    let selected = call.unwrap_or_else(|| id.clone());
    identifier(&selected)?;
    identifier(&id)?;
    let store = &context::<Viewer>(cx).store;
    let request = store
        .gateway_request(OWNER, &id)
        .await?
        .ok_or_else(not_found)?;
    let graph = if let Some(key) = &request.conversation {
        let snapshot = store.conversation(key, TRANSCRIPT_LIMITS).await?;
        snapshot
            .calls
            .contains_key(&selected)
            .then(|| expand(&snapshot))
            .transpose()?
    } else {
        None
    };
    if graph.is_none() && selected != id {
        return Err(not_found().into());
    }
    let notice = graph.is_none().then(|| {
        request.transcript_omission.map_or_else(
            || "No normalized transcript was captured.".to_owned(),
            |reason| format!("Transcript omitted ({reason})."),
        )
    });
    let selected_timing =
        (selected == id).then_some((request.event.started_at, request.event.duration_ns));
    let transcript = transcript_view(
        cx,
        &selected,
        graph.as_ref(),
        selected_timing,
        &[],
        TranscriptPage::Normalized(notice),
    )?;
    Ok(document(
        cx,
        "Normalized transcript",
        Some(TRANSCRIPT_SCRIPT),
        view! {
            (detail_heading(cx, "Normalized transcript", &id, &selected).boxed())
            (transcript.boxed())
        },
    ))
}

#[page("/conversation")]
pub(super) async fn conversation_page(cx: &Cx) -> Result<impl View> {
    let TranscriptQuery { id, call } = query(cx)?;
    identifier(&id)?;
    let key = ConversationKey {
        owner: OWNER.to_owned(),
        conversation: id,
    };
    let store = &context::<Viewer>(cx).store;
    if let Some(call) = &call {
        identifier(call)?;
    }
    let (snapshot, timings, headers) = tokio::try_join!(
        store.conversation(&key, TRANSCRIPT_LIMITS),
        store.request_summaries(
            OWNER,
            RequestQuery {
                conversation: Some(key.clone()),
                limit: 1_000,
                ..RequestQuery::default()
            },
        ),
        store.conversation_request_headers(&key, agents::REQUEST_HEADERS),
    )?;
    let requested = call
        .as_deref()
        .map(|id| {
            snapshot
                .calls
                .get(id)
                .map(|call| &call.header)
                .ok_or_else(not_found)
        })
        .transpose()?;
    let graph = expand(&snapshot)?;
    let (selected, transcripts) = subagents::selection(
        &key,
        snapshot.calls.values().map(|call| &call.header),
        &snapshot.nodes,
        &headers,
        &graph,
        requested,
    )
    .ok_or_else(not_found)?;
    let selected = selected.to_owned();
    let title = subagents::active_label(&transcripts).to_owned();
    let pin_fallback = requested.is_none() && transcripts.is_empty();
    let selected_timing = timings
        .iter()
        .find(|row| row.request_id == selected)
        .map(|row| (row.started_at, row.duration_ns));
    let details = transcript_view(
        cx,
        &selected,
        Some(&graph),
        selected_timing,
        &timings,
        TranscriptPage::Conversation(transcripts),
    )?;
    let session = url("/session", [("id", key.conversation.as_str())]);
    let atif = url("/conversation/atif", [("id", key.conversation.as_str())]);
    Ok(document(
        cx,
        "Conversation",
        Some(TRANSCRIPT_SCRIPT),
        view! {
            <header class="page-heading" if pin_fallback { data-fallback-call=(&selected) }>
                <div class="min-w-0">
                    <a href=(session) class="back-link">"← Session"</a>
                    <h1 class="page-title wrap-anywhere">(title)</h1>
                    <p class="page-identifier">(key.conversation)</p>
                </div>
                <div class="heading-actions">
                    <a class="button" href=(atif) download=(ATIF_FILENAME)>"Download session ATIF"</a>
                </div>
            </header>
            (details.boxed())
        },
    ))
}

#[derive(Debug, Deserialize)]
struct AtifQuery {
    id: String,
}

#[route(GET "/conversation/atif")]
pub(super) async fn download_atif(cx: &Cx) -> Result<([(header::HeaderName, String); 3], Body)> {
    let AtifQuery { id } = query(cx)?;
    identifier(&id)?;
    let session = AtifSession::load(&context::<Viewer>(cx).store, &id)
        .await?
        .ok_or_else(not_found)?;
    let (file, size) = tokio::task::spawn_blocking(move || -> mpx_store::Result<_> {
        let mut staged = atif_output()?;
        session.write_jsonl(&mut staged)?;
        let file = finish_atif_output(staged)?;
        let size = file.metadata()?.len();
        Ok((file, size))
    })
    .await??;
    let chunks = ReaderStream::new(tokio::fs::File::from_std(file)).map_ok(Frame::data);
    Ok((
        [
            (header::CONTENT_TYPE, "application/jsonl".to_owned()),
            (header::CONTENT_LENGTH, size.to_string()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{ATIF_FILENAME}\""),
            ),
        ],
        Body::new(StreamBody::new(chunks)),
    ))
}

fn expand(snapshot: &Conversation) -> mpx_store::Result<ConversationGraph> {
    let mut calls = Vec::with_capacity(snapshot.calls.len());
    for id in snapshot.calls.keys() {
        let call = snapshot
            .call(id)?
            .ok_or(Error::Invalid("missing compact call"))?;
        calls.push(call);
    }
    ConversationGraph::from_records(calls).map_err(|error| Error::Backend(Box::new(error)))
}

fn transcript_view(
    cx: &Cx,
    selected: &str,
    graph: Option<&ConversationGraph>,
    selected_timing: Option<(u64, u64)>,
    timings: &[RequestSummary],
    page: TranscriptPage,
) -> Result<impl View + use<>> {
    let call = graph.and_then(|graph| graph.call(selected));
    let history = graph.and_then(|graph| graph.history(selected));
    let timing = branch_timing(graph.zip(history.as_ref()), timings, selected_timing);
    let mut normalized = None;
    let details = if let Some((call, history)) = call.zip(history.as_ref()) {
        let record = &call.record;
        let messages = &history.messages;
        let response = display_response(&record.outcome);
        let response_model = response
            .map(|response| response.model.as_str())
            .filter(|model| !model.is_empty());
        let pairs = tools::Pairs::new(
            messages
                .iter()
                .enumerate()
                .map(|(index, node)| (messages.len() - index, node.message.content.as_slice()))
                .chain(response.map(|response| (0, response.content.as_slice()))),
        );
        let mut rendered = Vec::with_capacity(messages.len() + usize::from(response.is_some()));
        for (index, node) in messages.iter().enumerate() {
            let offset = messages.len() - index;
            if pairs.message_moved(offset) {
                continue;
            }
            let elapsed = timing.replies.get(&node.id).copied().map(elapsed_time);
            rendered.push(content::message_view(
                cx,
                (index, offset),
                node.message.role,
                elapsed,
                content::message_blocks(cx, &node.message.content, offset, &pairs)?,
            ));
        }
        let external = history.external_parent.map(ToString::to_string);
        if let Some(response) = response {
            rendered.push(content::message_view(
                cx,
                (messages.len(), 0),
                Role::Assistant,
                timing.outcome.map(elapsed_time),
                content::message_blocks(cx, &response.content, 0, &pairs)?,
            ));
        }
        if matches!(page, TranscriptPage::Normalized(_)) {
            normalized = Some(normalized::details(
                cx,
                record,
                timing.duration.map(compact_duration),
            )?);
        }
        Some(message_list(
            cx,
            response_model,
            rendered,
            external,
            response.is_some(),
        ))
    } else {
        None
    };
    Ok(conversation_layout(
        cx,
        page,
        details.map(ViewExt::boxed),
        normalized.map(ViewExt::boxed),
    ))
}

fn conversation_layout(
    cx: &Cx,
    page: TranscriptPage,
    details: Option<BoxView<'static>>,
    normalized: Option<BoxView<'static>>,
) -> impl View + use<> {
    let (transcripts, notice) = match page {
        TranscriptPage::Conversation(transcripts) => (transcripts, None),
        TranscriptPage::Normalized(notice) => (Vec::new(), notice),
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
            if let Some(normalized) = normalized {
                (normalized)
            }
        }
        .boxed()
    };
    let cx = cx.clone();
    view! {
        if !transcripts.is_empty() {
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
    messages: Vec<BoxView<'static>>,
    external: Option<String>,
    has_reply: bool,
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
            </header>
            <div class="transcript-body">
                if let Some(external) = external {
                    <p class="notice wrap-anywhere">"Earlier history is unavailable for response " <code>(external)</code>"."</p>
                }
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
    replies: HashMap<MessageId, u64>,
    outcome: Option<u64>,
    duration: Option<u64>,
}

fn branch_timing(
    branch: Option<(&ConversationGraph, &History<'_>)>,
    timings: &[RequestSummary],
    selected: Option<(u64, u64)>,
) -> BranchTiming {
    let selected_start = selected.filter(|(started_at, _)| *started_at != 0);
    let mut origin = selected_start.map(|(started_at, _)| started_at);
    let mut replies = HashMap::new();
    if let Some((graph, history)) = branch.filter(|_| !timings.is_empty()) {
        let requests: HashMap<_, _> = timings
            .iter()
            .map(|row| (row.request_id.as_str(), row))
            .collect();
        let mut producers = HashMap::<_, Option<&str>>::new();
        for call in graph.calls() {
            if let Some(output) = call.output {
                producers
                    .entry(output)
                    .and_modify(|id| *id = None)
                    .or_insert(Some(&call.record.id));
            }
        }
        for node in &history.messages {
            let row = producers
                .get(&node.id)
                .copied()
                .flatten()
                .and_then(|id| requests.get(id))
                .filter(|row| row.started_at != 0);
            if let Some(row) = row {
                origin = Some(origin.map_or(row.started_at, |start| start.min(row.started_at)));
                replies.insert(node.id, row.started_at.saturating_add(row.duration_ns));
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

pub(super) fn conversation_url(key: &ConversationKey, call: Option<&str>) -> String {
    url(
        "/conversation",
        std::iter::once(("id", key.conversation.as_str())).chain(call.map(|call| ("call", call))),
    )
}

#[cfg(test)]
mod tests {
    use mpx_protocol::{ContentBlock, Message, ModelRequest, ModelResponse};
    use mpx_store::{Bundle, CallRecord, Sqlite};
    use topcoat::router::{Body, Router, to_bytes};

    use super::*;
    use crate::trace::web::{browse::tests::captured_prompt, reuse::PromptCache};

    #[tokio::test]
    async fn conversation_reply_is_an_open_disclosure_without_a_header_link() {
        let store = Sqlite::memory().unwrap();
        let with_call = |id: &str, sequence, outcome| {
            let Bundle {
                request, attempts, ..
            } = captured_prompt(id, sequence, "hello", 100, None);
            Bundle {
                request,
                attempts,
                call: Some(
                    CallRecord::builder()
                        .id(id)
                        .sequence(sequence)
                        .request(
                            ModelRequest::builder()
                                .model("test")
                                .messages(vec![Message::text(Role::User, "hello")])
                                .build(),
                        )
                        .outcome(outcome)
                        .build(),
                ),
            }
        };
        store
            .ingest(vec![
                with_call(
                    "complete",
                    1,
                    CallOutcome::complete(
                        ModelResponse::builder()
                            .id("reply")
                            .model("test")
                            .content(vec![ContentBlock::text("hello back")])
                            .build(),
                    ),
                ),
                with_call(
                    "interrupted",
                    2,
                    CallOutcome::Interrupted {
                        partial: None,
                        error: None,
                    },
                ),
            ])
            .await
            .unwrap();
        let router = Router::builder()
            .with(Viewer {
                store,
                prompt_cache: PromptCache::default(),
            })
            .page(conversation_page)
            .build();
        for (call, has_reply) in [("complete", true), ("interrupted", false)] {
            let reply = router
                .handle(
                    http::Request::get(format!("/conversation?id=session&call={call}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await;
            assert_eq!(reply.status(), http::StatusCode::OK);
            let body = to_bytes(reply.into_body(), usize::MAX).await.unwrap();
            let html = str::from_utf8(&body).unwrap();
            assert!(!html.contains("href=\"#conversation-reply\""));
            assert!(!html.contains("Latest response"));
            let disclosure = html.split_once(r#"<details id="conversation-reply""#);
            assert_eq!(disclosure.is_some(), has_reply);
            if let Some((_, reply)) = disclosure {
                let (attributes, content) = reply.split_once('>').unwrap();
                assert!(attributes.contains(r#"open="open""#));
                assert!(content.starts_with(r#"<summary id="conversation-outcome""#));
                assert!(content.contains(r#"<span class="message-role">Assistant</span>"#));
                assert!(content.contains("hello back"));
            }
        }
    }
}
