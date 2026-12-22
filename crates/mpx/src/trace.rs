use std::{
    collections::BTreeMap,
    fs,
    io::{self, IsTerminal as _, Seek as _, Write},
    os::unix::fs::OpenOptionsExt as _,
    path::{Path, PathBuf},
};

use mpx_atif::v2;
use mpx_store::{Conversation, ConversationKey, Sqlite, StoreBackend};
use mpx_tower::BoxError;
use serde_json::Value;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

use crate::{ExportFormat, OWNER, TraceAction, create_private_dir, invalid};

mod cost;
mod web;

pub(crate) use cost::price_bundle;

pub(crate) async fn create(path: Option<PathBuf>) -> Result<(PathBuf, Sqlite), BoxError> {
    let path = path.map_or_else(default_path, Ok)?;
    let directory = path
        .parent()
        .ok_or_else(|| invalid("missing trace directory"))?;
    if !directory.as_os_str().is_empty() {
        create_private_dir(directory)?;
    }
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
    {
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    let database = Sqlite::open(&path).await?;
    Ok((path, database))
}

fn default_path() -> Result<PathBuf, BoxError> {
    Ok(crate::state_dir()?.join("trace.sqlite3"))
}

pub(crate) async fn inspect(action: TraceAction) -> Result<(), BoxError> {
    let stdout = io::stdout();
    let terminal = stdout.is_terminal();
    let mut writer = io::BufWriter::new(stdout);
    match action {
        TraceAction::List { path } => {
            list_sessions(&open(path).await?, &mut writer, terminal).await?;
        }
        TraceAction::Export {
            session_id,
            path,
            format,
            output,
        } => {
            let id = session_id.trim();
            if id.contains(',') || id.eq_ignore_ascii_case("all") || id == "*" {
                return Err(invalid("specify one session ID from 'mpx trace list'"));
            }
            let gzip = format == ExportFormat::Warc
                && output
                    .as_deref()
                    .and_then(Path::extension)
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"));
            mpx_store::key_part(id)?;
            let store = open(path).await?;
            match format {
                ExportFormat::V1 => {
                    export_atif_v1(&store, id, output.as_deref(), &mut writer).await?;
                }
                ExportFormat::V2 => export_atif(&store, id, output.as_deref(), &mut writer).await?,
                ExportFormat::V2Events => {
                    export_atif_v2_events(&store, id, output.as_deref(), &mut writer).await?;
                }
                ExportFormat::Warc => {
                    export_warc(&store, id, gzip, output.as_deref(), &mut writer).await?;
                }
            }
        }
        TraceAction::Serve { path, host, port } => {
            return web::serve(&path.map_or_else(default_path, Ok)?, (host, port).into()).await;
        }
    }
    writer.flush()?;
    Ok(())
}

async fn export_warc(
    store: &Sqlite,
    id: &str,
    gzip: bool,
    output: Option<&Path>,
    writer: &mut impl Write,
) -> Result<(), BoxError> {
    if let Some(path) = output {
        let parent = path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut staged = tempfile::NamedTempFile::new_in(parent)?;
        write_exported_warc(store, id, gzip, &mut staged).await?;
        staged.persist_noclobber(path)?;
    } else {
        write_exported_warc(store, id, gzip, writer).await?;
    }
    Ok(())
}

async fn write_exported_warc(
    store: &Sqlite,
    id: &str,
    gzip: bool,
    writer: &mut impl Write,
) -> Result<(), BoxError> {
    if !write_session_warc(store, id, gzip, writer).await? {
        return Err(invalid(format!("no session found for {id}")));
    }
    Ok(())
}

/// Stream one session's WARC records, optionally as independent gzip members.
pub(crate) async fn write_session_warc(
    store: &Sqlite,
    id: &str,
    gzip: bool,
    writer: &mut impl Write,
) -> mpx_store::Result<bool> {
    Ok(store
        .export_session_warc(OWNER, id, |bytes| write_warc_record(writer, gzip, bytes))
        .await?
        .is_some())
}

fn write_warc_record(writer: &mut impl Write, gzip: bool, bytes: &[u8]) -> mpx_store::Result<()> {
    if gzip {
        let mut encoder =
            flate2::write::GzEncoder::new(&mut *writer, flate2::Compression::default());
        encoder.write_all(bytes)?;
        encoder.finish()?;
    } else {
        writer.write_all(bytes)?;
    }
    Ok(())
}

async fn open(path: Option<PathBuf>) -> Result<Sqlite, BoxError> {
    Ok(Sqlite::open_read_only(path.map_or_else(default_path, Ok)?).await?)
}

#[derive(Debug)]
pub(crate) struct AtifV2Session {
    conversation: Conversation,
    extensions: Vec<v2::ExtensionRecord>,
}

fn annotation_payload(annotation: mpx_store::AnnotationRecord) -> v2::ExtensionPayload {
    use v2::ExtensionPayload;

    if annotation.target == mpx_store::AnnotationTarget::Session {
        return ExtensionPayload {
            namespace: annotation.namespace,
            data: annotation.data,
        };
    }

    // ATIF extension rows cannot address individual requests, calls, or actions.
    ExtensionPayload {
        namespace: "mpx.annotation".into(),
        data: serde_json::Map::from_iter([
            ("target".into(), annotation.target.as_str().into()),
            ("target_id".into(), annotation.target_id.into()),
            ("updated_at".into(), annotation.updated_at.into()),
            ("namespace".into(), annotation.namespace.into()),
            ("data".into(), Value::Object(annotation.data)),
        ]),
    }
}

impl AtifV2Session {
    pub(crate) async fn load(store: &Sqlite, session_id: &str) -> mpx_store::Result<Option<Self>> {
        let Some((key, conversation)) = load_exportable_conversation(store, session_id).await?
        else {
            return Ok(None);
        };

        let extensions = store
            .annotations(&key, None, None)
            .await?
            .into_iter()
            .map(|annotation| {
                v2::ExtensionRecord::builder()
                    .session_id(session_id)
                    .extension(annotation_payload(annotation))
                    .build()
            })
            .collect();

        Ok(Some(Self {
            conversation,
            extensions,
        }))
    }

    pub(crate) fn as_input(&self) -> v2::SessionInput<'_> {
        v2::SessionInput {
            graph: &self.conversation.transcript,
            extensions: &self.extensions,
        }
    }
}

async fn export_atif_v1(
    store: &Sqlite,
    id: &str,
    output: Option<&Path>,
    writer: &mut impl Write,
) -> Result<(), BoxError> {
    let session = AtifSession::load(store, id)
        .await?
        .ok_or_else(|| invalid(format!("no exportable trajectory for session {id}")))?;
    if let Some(path) = output {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut staged = tempfile::NamedTempFile::new_in(parent)?;
        session.write_jsonl(&mut staged)?;
        staged.persist_noclobber(path)?;
    } else {
        let mut staged = atif_output()?;
        session.write_jsonl(&mut staged)?;
        io::copy(&mut finish_atif_output(staged)?, writer)?;
    }
    Ok(())
}

async fn export_atif_v2_events(
    store: &Sqlite,
    id: &str,
    output: Option<&Path>,
    writer: &mut impl Write,
) -> Result<(), BoxError> {
    let session = AtifV2Session::load(store, id)
        .await?
        .ok_or_else(|| invalid(format!("no exportable trajectory for session {id}")))?;
    let doc = v2::project_session_events(&[session.as_input()], &v2::EventsOptions::default())?;
    if let Some(path) = output {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut staged = tempfile::NamedTempFile::new_in(parent)?;
        v2::write_events_jsonl(&doc, &mut staged)?;
        staged.persist_noclobber(path)?;
    } else {
        v2::write_events_jsonl(&doc, writer)?;
    }
    Ok(())
}

async fn export_atif(
    store: &Sqlite,
    id: &str,
    output: Option<&Path>,
    writer: &mut impl Write,
) -> Result<(), BoxError> {
    if let Some(path) = output
        && !path.as_os_str().as_encoded_bytes().ends_with(b".tar.zst")
    {
        return Err(invalid("output filename must end in .tar.zst"));
    }
    let session = AtifV2Session::load(store, id)
        .await?
        .ok_or_else(|| invalid(format!("no exportable trajectory for session {id}")))?;
    let options = v2::ProjectOptions::builder()
        .truncation(v2::TruncationConfig {
            offload_blobs: output.is_some(),
            ..v2::TruncationConfig::default()
        })
        .build();
    let (doc, blobs) = v2::project_sessions(&[session.as_input()], &options)?;
    if let Some(path) = output {
        let events =
            v2::project_session_events(&[session.as_input()], &v2::EventsOptions::default())?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut staged = tempfile::NamedTempFile::new_in(parent)?;
        let store = store.clone();
        let staged = tokio::task::spawn_blocking(move || {
            write_archive(&store, &doc, &blobs, &events, &mut staged)?;
            Ok::<_, mpx_atif::Error>(staged)
        })
        .await??;
        staged.persist_noclobber(path)?;
    } else {
        v2::write_trajectories_jsonl(&doc, writer)?;
    }
    Ok(())
}

// Called on a blocking worker for both CLI and web exports. Resolve uploads
// lazily while writing the tar so large sessions need no second media cache.
fn write_archive(
    store: &Sqlite,
    doc: &v2::AtifTrajectoriesDocument,
    blobs: &[v2::OffloadedBlob],
    events: &v2::AtifEventsDocument,
    writer: impl Write,
) -> mpx_atif::Result<()> {
    let runtime = tokio::runtime::Handle::current();
    v2::write_archive_tar_zst_with_resolver(doc, blobs, Some(events), writer, |digest| {
        Ok(runtime
            .block_on(store.get_blob(OWNER, digest))
            .map_err(io::Error::other)?)
    })
}

fn atif_output() -> io::Result<io::BufWriter<fs::File>> {
    Ok(io::BufWriter::with_capacity(
        256 * 1024,
        tempfile::tempfile()?,
    ))
}

fn finish_atif_output(buffered: io::BufWriter<fs::File>) -> io::Result<fs::File> {
    let mut file = buffered
        .into_inner()
        .map_err(io::IntoInnerError::into_error)?;
    file.rewind()?;
    Ok(file)
}

struct AtifSession {
    conversation: Conversation,
    timestamps: BTreeMap<String, String>,
}

impl AtifSession {
    async fn load(store: &Sqlite, session_id: &str) -> mpx_store::Result<Option<Self>> {
        let Some((_, conversation)) = load_exportable_conversation(store, session_id).await? else {
            return Ok(None);
        };
        let timestamps = atif_timestamps(&conversation)?;
        Ok(Some(Self {
            conversation,
            timestamps,
        }))
    }

    fn write_jsonl(&self, writer: &mut impl Write) -> mpx_store::Result<usize> {
        let mut documents = 0;
        self.visit(|trajectory| {
            write_atif(writer, trajectory)?;
            documents += 1;
            Ok(())
        })?;
        Ok(documents)
    }

    fn visit(
        &self,
        mut visit: impl FnMut(&Value) -> mpx_store::Result<()>,
    ) -> mpx_store::Result<()> {
        mpx_atif::v1::visit_session(
            &self.conversation.transcript,
            Some(&self.timestamps),
            |trajectory| visit(&trajectory),
        )
    }
}

async fn load_exportable_conversation(
    store: &Sqlite,
    session_id: &str,
) -> mpx_store::Result<Option<(ConversationKey, Conversation)>> {
    let key = ConversationKey {
        owner: OWNER.to_owned(),
        conversation: session_id.to_owned(),
    };
    let conversation = store.conversation(&key).await?;
    if conversation
        .transcript
        .tips_with_policy(mpx_graph::TipPolicy::IncludeInterrupted)
        .len()
        == 0
    {
        return Ok(None);
    }
    Ok(Some((key, conversation)))
}

fn write_atif(writer: &mut impl Write, trajectory: &Value) -> mpx_store::Result<()> {
    serde_json::to_writer(&mut *writer, trajectory)?;
    writeln!(writer)?;
    Ok(())
}

fn format_timestamp(nanos: u64) -> Result<String, time::Error> {
    Ok(OffsetDateTime::from_unix_timestamp_nanos(i128::from(nanos))?.format(&Rfc3339)?)
}

fn atif_timestamps(conversation: &Conversation) -> mpx_store::Result<BTreeMap<String, String>> {
    conversation
        .transcript
        .call_metrics()
        .iter()
        .filter_map(|(id, m)| m.observed_at_ns.filter(|n| *n != 0).map(|n| (id, n)))
        .map(|(id, n)| Ok((id.clone(), format_timestamp(n).map_err(io::Error::other)?)))
        .collect()
}

async fn list_sessions(
    store: &Sqlite,
    writer: &mut impl Write,
    terminal: bool,
) -> Result<(), BoxError> {
    let mut write_row = |session_id: &str, model: &str| {
        if terminal {
            writeln!(writer, "{session_id:<36}  {model}")
        } else {
            writeln!(writer, "{session_id}\t{model}")
        }
    };
    write_row("SESSION ID", "MODEL")?;
    let mut cursor = None;
    loop {
        let page = store.session_summaries(OWNER, cursor, 0).await?;
        let Some(last) = page.last() else {
            return Ok(());
        };
        cursor = Some((last.started_at, last.id.clone()));
        for entry in page {
            write_row(&entry.id, entry.model.as_deref().unwrap_or("-"))?;
        }
    }
}

#[cfg(test)]
mod tests {
    use mpx_model::Usage;
    use mpx_store::{
        AttemptLog, Bundle, HttpMetadata, Outcome, RequestCompletion, RequestLog, Sqlite,
    };

    use super::*;

    fn sample_bundle(
        session: &str,
        request_id: &str,
        started_at: u64,
        model: Option<&str>,
    ) -> Bundle {
        let event = RequestCompletion {
            started_at,
            observed_at: started_at + 10_000_000,
            duration_ns: 42_000_000,
            time_to_first_token_ns: None,
            time_per_output_token_ns: None,
            protocol: Some("responses".into()),
            operation: Some("generate".into()),
            provider: Some("openai".into()),
            model: model.map(str::to_owned),
            response_model: None,
            service_tier: None,
            http: HttpMetadata {
                status: Some(200),
                ..HttpMetadata::default()
            },
            outcome: Outcome::Complete,
            error: None,
            streaming: false,
            stream_end: None,
            usage: Usage::default(),
            cost: None,
            trace: None,
            attributes: BTreeMap::new(),
            extensions: mpx_model::Extensions::new(),
            source: None,
        };
        Bundle {
            request: RequestLog {
                call_kind: None,
                owner: OWNER.into(),
                request_id: request_id.into(),
                conversation: ConversationKey::from_session(OWNER, session),
                event: event.clone(),
                diagnostics: Vec::new(),
                transcript_omission: None,
                raw: None,
                raw_omission: None,
            },
            attempts: vec![AttemptLog {
                ordinal: 0,
                estimate: None,
                event,
                sent_tier: None,
                cache_write_hint: mpx_model::CacheWriteHint::default(),
                usage_incomplete: false,
                raw: None,
                raw_omission: None,
            }],
            call: None,
        }
    }

    #[test]
    fn format_timestamp_renders_rfc3339_utc() {
        assert_eq!(format_timestamp(0).unwrap(), "1970-01-01T00:00:00Z");
        assert_eq!(
            format_timestamp(1_700_000_000_123_456_789).unwrap(),
            "2023-11-14T22:13:20.123456789Z"
        );
    }

    #[tokio::test]
    async fn list_sessions_renders_tsv_and_terminal_tables() {
        let store = Sqlite::memory().await.unwrap();
        store
            .ingest(vec![
                sample_bundle("sess-a", "req-1", 100, Some("gpt-5")),
                sample_bundle("sess-b", "req-2", 200, None),
            ])
            .await
            .unwrap();

        let mut tsv = Vec::new();
        list_sessions(&store, &mut tsv, false).await.unwrap();
        let tsv = String::from_utf8(tsv).unwrap();
        let lines: Vec<_> = tsv.lines().collect();
        assert_eq!(lines[0], "SESSION ID\tMODEL");
        assert_eq!(lines[1], "sess-b\t-");
        assert_eq!(lines[2], "sess-a\tgpt-5");

        let mut tty = Vec::new();
        list_sessions(&store, &mut tty, true).await.unwrap();
        let tty = String::from_utf8(tty).unwrap();
        assert!(tty.contains("SESSION ID"));
        assert!(tty.contains("sess-a"));
        assert!(tty.contains("gpt-5"));
    }
}
