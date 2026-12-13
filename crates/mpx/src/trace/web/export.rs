use futures_util::TryStreamExt as _;
use http::header;
use http_body_util::StreamBody;
use hyper::body::Frame;
use mpx_store::Error;
use serde::Deserialize;
use tokio_util::io::ReaderStream;
use topcoat::{
    Result,
    context::{Cx, context},
    router::{Body, error::not_found, route},
};

use super::{Viewer, explorer, identifier, query, url};
use crate::trace::{AtifSession, AtifV2Session, atif_output, finish_atif_output};

#[cfg(test)]
mod tests;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConversationQuery {
    id: String,
    branch: Option<String>,
}

// Old branch bookmarks pin a call, not the current tip of its session.
#[route(GET "/conversation")]
pub(super) async fn legacy_conversation(cx: &Cx) -> Result<http::Response<Body>> {
    let ConversationQuery { id, branch } = query(cx)?;
    identifier(&id)?;
    let destination = if let Some(call) = branch {
        identifier(&call)?;
        let model = explorer::load(context::<Viewer>(cx), &id)
            .await?
            .ok_or_else(not_found)?;
        if model.snapshot().call_path(&call).is_none() {
            return Err(not_found().into());
        }
        url("/session", [("id", id.as_str()), ("call", call.as_str())])
    } else {
        url("/session", [("id", id.as_str())])
    };
    Ok(http::Response::builder()
        .status(http::StatusCode::SEE_OTHER)
        .header(header::LOCATION, destination)
        .body(Body::empty())?)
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

#[derive(Debug, Deserialize)]
struct MarkdownQuery {
    id: String,
}

#[route(GET "/conversation/markdown")]
pub(super) async fn download_markdown(
    cx: &Cx,
) -> Result<([(header::HeaderName, String); 3], Body)> {
    use std::fmt::Write as _;

    let MarkdownQuery { id } = query(cx)?;
    identifier(&id)?;
    let session = AtifV2Session::load(&context::<Viewer>(cx).store, &id)
        .await?
        .ok_or_else(not_found)?;
    let md = tokio::task::spawn_blocking(move || -> mpx_store::Result<String> {
        let options = mpx_atif::v2::ProjectOptions::builder()
            .truncation(mpx_atif::v2::TruncationConfig::disabled())
            .build();
        let (doc, _) = mpx_atif::v2::project_sessions(&[session.as_input()], &options)
            .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
        let mut out = String::new();
        let _ = writeln!(out, "# Session `{id}`\n");
        for traj in &doc.trajectories {
            let _ = writeln!(out, "## Trajectory `{}`\n", traj.trajectory_id);
            for step in &traj.steps {
                let num = step.step_id.unwrap_or_default();
                let _ = writeln!(out, "### Step {num} ({})\n", step.source);
                for part in &step.content {
                    if let Some(text) = &part.text {
                        let _ = writeln!(out, "{text}\n");
                    } else if let Some(reasoning) = &part.reasoning {
                        let body = reasoning.text.as_deref().unwrap_or("Unavailable");
                        let _ = writeln!(
                            out,
                            "<details><summary>Reasoning</summary>\n\n{body}\n\n</details>\n"
                        );
                    }
                }
                for action in &step.actions {
                    let name = action.name.as_deref().unwrap_or(&action.action_id);
                    let status = if action.errored == Some(true) {
                        " (failed)"
                    } else {
                        ""
                    };
                    let _ = writeln!(out, "#### Tool `{name}`{status}\n");
                    if let Some(args) = &action.arguments
                        && let Ok(pretty) = serde_json::to_string_pretty(args)
                    {
                        let _ = writeln!(out, "```json\n{pretty}\n```\n");
                    }
                    for p in &action.output {
                        if let Some(text) = &p.text {
                            let _ = writeln!(out, "```text\n{text}\n```\n");
                        }
                    }
                }
            }
        }
        Ok(out)
    })
    .await??;
    let bytes = md.into_bytes();
    let len = bytes.len().to_string();
    Ok((
        [
            (header::CONTENT_TYPE, "text/markdown; charset=utf-8".into()),
            (header::CONTENT_LENGTH, len),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"session.md\"".into(),
            ),
        ],
        Body::from(bytes),
    ))
}
