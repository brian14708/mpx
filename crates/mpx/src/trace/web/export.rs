use std::{borrow::Cow, sync::Arc};

use futures_util::TryStreamExt as _;
use http::header;
use http_body_util::StreamBody;
use hyper::body::Frame;
use mpx_atif::v2;
use mpx_store::Error;
use serde::Deserialize;
use tokio_util::io::ReaderStream;
use topcoat::{
    Result,
    context::{Cx, context},
    router::{Body, error::not_found, route},
};

use super::{Viewer, explorer, identifier, query};
use crate::trace::{
    AtifSession, AtifV2Session, atif_output, finish_atif_output, write_session_warc,
};

#[cfg(test)]
mod tests;

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum AtifFormat {
    #[default]
    V1,
    V2,
    V2Events,
    V2Archive,
}

#[derive(Debug, Deserialize)]
struct AtifQuery {
    id: String,
    #[serde(default)]
    format: AtifFormat,
}

// A direct download needs only the graph. When the explorer is already open,
// reuse its immutable graph and untruncated projection.
enum ExportSession {
    Cached(Arc<explorer::Model>),
    Direct(Box<AtifV2Session>),
}

impl ExportSession {
    async fn load(viewer: &Viewer, id: &str) -> Result<Self> {
        // Downloads always use the recorded metrics, even after viewing a new estimate.
        if let (_, Some(model)) = explorer::cached(viewer, id).await?
            && !model.has_viewer_estimates
        {
            return Ok(Self::Cached(model));
        }
        let session = AtifV2Session::load(&viewer.store, id)
            .await?
            .ok_or_else(not_found)?;
        Ok(Self::Direct(Box::new(session)))
    }

    fn input(&self) -> v2::SessionInput<'_> {
        match self {
            Self::Cached(model) => model.session.as_input(),
            Self::Direct(session) => session.as_input(),
        }
    }

    fn document(
        &self,
        truncation: v2::TruncationConfig,
    ) -> mpx_store::Result<(
        Cow<'_, v2::AtifTrajectoriesDocument>,
        Vec<v2::OffloadedBlob>,
    )> {
        // Reproject archives for media offloading and sessions with interruptions
        // because the explorer omits interrupted tips from conversation navigation.
        if !truncation.offload_blobs
            && let Self::Cached(model) = self
            && !model.graph().call_paths().any(|path| {
                matches!(
                    path.envelope.outcome,
                    mpx_graph::CallOutcome::Interrupted { .. }
                )
            })
        {
            let mut doc = Cow::Borrowed(&model.doc);
            if truncation.max_inline_bytes.is_some() {
                let _ = v2::apply_truncation(doc.to_mut(), &truncation);
            }
            return Ok((doc, Vec::new()));
        }
        let options = v2::ProjectOptions::builder().truncation(truncation).build();
        let (doc, blobs) = v2::project_sessions(&[self.input()], &options)
            .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
        Ok((Cow::Owned(doc), blobs))
    }
}

#[route(GET "/conversation/atif")]
pub(super) async fn download_atif(cx: &Cx) -> Result<([(header::HeaderName, String); 3], Body)> {
    let AtifQuery { id, format } = query(cx)?;
    identifier(&id)?;
    if !matches!(format, AtifFormat::V1) {
        let archive = matches!(format, AtifFormat::V2Archive);
        let events_only = matches!(format, AtifFormat::V2Events);
        let viewer = context::<Viewer>(cx);
        let session = ExportSession::load(viewer, &id).await?;
        let store = viewer.store.clone();
        let (file, size) = tokio::task::spawn_blocking(move || -> mpx_store::Result<_> {
            let input = [session.input()];
            let mut staged = atif_output()?;
            if events_only {
                let doc = v2::project_session_events(&input, &v2::EventsOptions::default())
                    .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
                v2::write_events_jsonl(&doc, &mut staged)
                    .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
            } else {
                let (doc, blobs) = session.document(v2::TruncationConfig {
                    offload_blobs: archive,
                    ..v2::TruncationConfig::default()
                })?;
                if archive {
                    let events = v2::project_session_events(&input, &v2::EventsOptions::default())
                        .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
                    crate::trace::write_archive(&store, &doc, &blobs, &events, &mut staged)
                        .map_err(|err| Error::Io(std::io::Error::other(err.to_string())))?;
                } else {
                    v2::write_trajectories_jsonl(&doc, &mut staged)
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
        let chunks = ReaderStream::with_capacity(tokio::fs::File::from_std(file), 128 * 1024)
            .map_ok(Frame::data);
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
    let chunks = ReaderStream::with_capacity(tokio::fs::File::from_std(file), 128 * 1024)
        .map_ok(Frame::data);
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
struct WarcQuery {
    id: String,
    #[serde(default)]
    gzip: bool,
}

#[route(GET "/conversation/warc")]
pub(super) async fn download_warc(cx: &Cx) -> Result<([(header::HeaderName, String); 3], Body)> {
    let WarcQuery { id, gzip } = query(cx)?;
    identifier(&id)?;
    let store = context::<Viewer>(cx).store.clone();
    let mut staged = atif_output().map_err(Error::from)?;
    if !write_session_warc(&store, &id, gzip, &mut staged).await? {
        return Err(not_found().into());
    }
    let file = finish_atif_output(staged).map_err(Error::from)?;
    let size = file.metadata().map_err(Error::from)?.len();
    let chunks = ReaderStream::with_capacity(tokio::fs::File::from_std(file), 128 * 1024)
        .map_ok(Frame::data);
    let filename = if gzip {
        "session.warc.gz"
    } else {
        "session.warc"
    };
    Ok((
        [
            (header::CONTENT_TYPE, "application/warc".into()),
            (header::CONTENT_LENGTH, size.to_string()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{filename}\""),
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
    let session = ExportSession::load(context::<Viewer>(cx), &id).await?;
    let md = tokio::task::spawn_blocking(move || -> mpx_store::Result<String> {
        let (doc, _) = session.document(v2::TruncationConfig::disabled())?;
        let mut out = String::new();
        let write_data = |out: &mut String, data: &serde_json::Map<String, serde_json::Value>| {
            if let Ok(pretty) = serde_json::to_string_pretty(data) {
                let _ = writeln!(out, "```json\n{pretty}\n```\n");
            }
        };
        let _ = writeln!(out, "# Session `{id}`\n");
        for traj in &doc.trajectories {
            let _ = writeln!(out, "## Trajectory `{}`\n", traj.trajectory_id);
            for step in &traj.steps {
                let num = step.step_id.unwrap_or_default();
                let _ = writeln!(out, "### Step {num} ({})\n", step.source);
                if let Some(compaction) = &step.compaction {
                    let _ = writeln!(out, "**Context compacted**\n");
                    if let Some(summary) = &compaction.summary {
                        let _ = writeln!(out, "{summary}\n");
                    }
                }
                if let Some(error) = &step.error {
                    let _ = writeln!(out, "**Error**\n");
                    if let Some(code) = &error.code {
                        let _ = writeln!(out, "`{code}`\n");
                    }
                    if let Some(message) = &error.message {
                        let _ = writeln!(out, "{message}\n");
                    }
                }
                for part in &step.content {
                    if let Some(text) = &part.text {
                        let _ = writeln!(out, "{text}\n");
                    } else if let Some(data) = &part.data {
                        write_data(&mut out, data);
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
                    if let Some(args) = &action.arguments {
                        write_data(&mut out, args);
                    }
                    for p in &action.output {
                        if let Some(text) = &p.text {
                            let _ = writeln!(out, "```text\n{text}\n```\n");
                        } else if let Some(data) = &p.data {
                            write_data(&mut out, data);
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
