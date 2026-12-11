use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{self, IsTerminal as _, Seek as _, Write},
    os::unix::fs::OpenOptionsExt as _,
    path::{Path, PathBuf},
};

use mpx_graph::ThreadCall;
use mpx_store::{Conversation, ConversationKey, Cursor, RequestQuery, Sqlite, StoreBackend};
use mpx_tower::BoxError;
use serde_json::Value;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

use crate::{OWNER, TraceAction, create_private_dir, hex_bytes, invalid};

mod atif;
mod web;

// Compacting calls render the full captured replacement context in the audit history.
const fn projection_offset(call: &ThreadCall<'_>) -> usize {
    if call.compaction.is_some() {
        0
    } else {
        call.submitted_from
    }
}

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
        TraceAction::Requests { path } => {
            list_requests(&open(path).await?, &mut writer, terminal).await?;
        }
        TraceAction::Export {
            scope,
            path,
            output,
        } => {
            let mut sessions = Vec::new();
            if scope != "all" {
                let mut seen = HashSet::new();
                for id in scope.split(',').map(str::trim) {
                    if id.eq_ignore_ascii_case("all") || id == "*" {
                        return Err(invalid("use 'all' by itself to export the full trace"));
                    }
                    mpx_store::key_part(id)?;
                    if seen.insert(id) {
                        sessions.push(id);
                    }
                }
            }
            let store = open(path).await?;
            if let Some(output) = output {
                return export_atif_files(&store, &output, &sessions).await;
            }
            export_atif(&store, &mut writer, &sessions).await?;
        }
        TraceAction::Serve { path, host, port } => {
            return web::serve(&path.map_or_else(default_path, Ok)?, (host, port).into()).await;
        }
    }
    writer.flush()?;
    Ok(())
}

async fn open(path: Option<PathBuf>) -> Result<Sqlite, BoxError> {
    Ok(Sqlite::open_read_only(path.map_or_else(default_path, Ok)?).await?)
}

async fn export_atif_files(
    store: &Sqlite,
    output: &Path,
    sessions: &[&str],
) -> Result<(), BoxError> {
    let staged = stage_directory(output, ".mpx-atif-")?;
    visit_atif_sessions(store, sessions, |session| {
        session.write_files(staged.path())
    })
    .await?;
    publish_directory(&staged, output)
}

fn stage_directory(output: &Path, prefix: &str) -> Result<tempfile::TempDir, BoxError> {
    if output.try_exists()? {
        return Err(invalid(format!(
            "output already exists: {}",
            output.display()
        )));
    }
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    Ok(tempfile::Builder::new().prefix(prefix).tempdir_in(parent)?)
}

fn publish_directory(staged: &tempfile::TempDir, output: &Path) -> Result<(), BoxError> {
    // Claim the destination so concurrent exporters cannot replace one another's files.
    fs::create_dir(output)?;
    if let Err(error) = fs::rename(staged.path(), output) {
        let _ = fs::remove_dir(output);
        return Err(error.into());
    }
    Ok(())
}

async fn export_atif(
    store: &Sqlite,
    writer: &mut impl Write,
    sessions: &[&str],
) -> Result<(), BoxError> {
    // Publish the export only after all selected projections succeed.
    let mut staged = atif_output()?;
    visit_atif_sessions(store, sessions, |session| {
        session.write_jsonl(&mut staged).map(|_| ())
    })
    .await?;
    io::copy(&mut finish_atif_output(staged)?, writer)?;
    Ok(())
}

async fn visit_atif_sessions(
    store: &Sqlite,
    sessions: &[&str],
    mut visit: impl FnMut(AtifSession) -> mpx_store::Result<()>,
) -> Result<(), BoxError> {
    if sessions.is_empty() {
        let mut cursor = None;
        loop {
            let page = store.conversations(OWNER, cursor, 0).await?;
            let Some(last) = page.last() else { break };
            cursor = Some(last.clone());
            for entry in page {
                if let Some(session) = AtifSession::load(store, &entry.key.conversation).await? {
                    visit(session)?;
                }
            }
        }
    } else {
        for &id in sessions {
            let session = AtifSession::load(store, id)
                .await?
                .ok_or_else(|| invalid(format!("no exportable trajectory for session {id}")))?;
            visit(session)?;
        }
    }
    Ok(())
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
        let key = ConversationKey {
            owner: OWNER.to_owned(),
            conversation: session_id.to_owned(),
        };
        let conversation = store.conversation(&key).await?;
        if conversation.transcript.tips().len() == 0 {
            return Ok(None);
        }
        let timestamps = atif_timestamps(store, &conversation).await?;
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

    fn write_files(&self, directory: &Path) -> mpx_store::Result<()> {
        self.visit(|trajectory| {
            let (digest, _) = mpx_protocol::json::digest_counted(&(
                &trajectory["session_id"],
                &trajectory["trajectory_id"],
            ))?;
            let path = directory.join(format!("{}.json", hex_bytes(&digest)));
            let file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)?;
            let mut writer = io::BufWriter::new(file);
            write_atif(&mut writer, trajectory)?;
            writer.flush()?;
            Ok(())
        })
    }

    fn visit(
        &self,
        mut visit: impl FnMut(&Value) -> mpx_store::Result<()>,
    ) -> mpx_store::Result<()> {
        atif::visit_session(
            &self.conversation.transcript,
            Some(&self.timestamps),
            |trajectory| visit(&trajectory),
        )
    }
}

fn write_atif(writer: &mut impl Write, trajectory: &Value) -> mpx_store::Result<()> {
    serde_json::to_writer(&mut *writer, trajectory)?;
    writeln!(writer)?;
    Ok(())
}

fn format_timestamp(nanos: u64) -> Result<String, time::Error> {
    Ok(OffsetDateTime::from_unix_timestamp_nanos(i128::from(nanos))?.format(&Rfc3339)?)
}

async fn atif_timestamps(
    store: &Sqlite,
    conversation: &Conversation,
) -> mpx_store::Result<BTreeMap<String, String>> {
    store
        .conversation_call_timestamps(&conversation.key)
        .await?
        .into_iter()
        .filter(|(id, nanos)| {
            *nanos != 0 && conversation.transcript.snapshot().call_path(id).is_some()
        })
        .map(|(id, nanos)| Ok((id, format_timestamp(nanos).map_err(io::Error::other)?)))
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

const REQUEST_COLUMNS: [(&str, usize); 8] = [
    ("SESSION ID", 36),
    ("REQUEST ID", 36),
    ("PROTOCOL", 12),
    ("OPERATION", 11),
    ("MODEL", 20),
    ("STATUS", 6),
    ("OUTCOME", 11),
    ("DURATION (ms)", 13),
];

fn write_request_row(
    writer: &mut impl Write,
    fields: [&str; REQUEST_COLUMNS.len()],
    terminal: bool,
) -> io::Result<()> {
    if terminal {
        let (duration, fields) = fields.split_last().expect("list has columns");
        for (field, (_, width)) in fields.iter().zip(REQUEST_COLUMNS) {
            write!(writer, "{field:<width$}  ")?;
        }
        writeln!(
            writer,
            "{duration:>width$}",
            width = REQUEST_COLUMNS[fields.len()].1
        )
    } else {
        writeln!(writer, "{}", fields.join("\t"))
    }
}

async fn list_requests(
    store: &Sqlite,
    writer: &mut impl Write,
    terminal: bool,
) -> Result<(), BoxError> {
    write_request_row(writer, REQUEST_COLUMNS.map(|(name, _)| name), terminal)?;
    let mut query = RequestQuery::default();
    if terminal {
        let divider = REQUEST_COLUMNS.map(|(_, width)| "-".repeat(width));
        write_request_row(writer, divider.each_ref().map(String::as_str), terminal)?;
    }
    loop {
        let page = store.request_summaries(OWNER, query.clone()).await?;
        let Some(last) = page.last() else {
            return Ok(());
        };
        for row in &page {
            let status = row
                .status
                .map_or_else(|| "-".to_owned(), |status| status.to_string());
            let duration = (row.duration_ns / 1_000_000).to_string();
            write_request_row(
                writer,
                [
                    row.session_id.as_deref().unwrap_or("-"),
                    &row.request_id,
                    row.protocol.as_deref().unwrap_or("-"),
                    row.operation.as_deref().unwrap_or("-"),
                    row.model.as_deref().unwrap_or("-"),
                    &status,
                    row.outcome.as_str(),
                    &duration,
                ],
                terminal,
            )?;
        }
        query.cursor = Some(Cursor {
            started_at: last.started_at,
            request_id: last.request_id.clone(),
        });
    }
}

#[cfg(test)]
mod tests {
    use mpx_protocol::Usage;
    use mpx_store::{AttemptLog, Bundle, Event, HttpMetadata, Outcome, RequestLog, Sqlite};

    use super::*;

    fn sample_bundle(
        session: &str,
        request_id: &str,
        started_at: u64,
        model: Option<&str>,
    ) -> Bundle {
        let event = Event {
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
            extensions: mpx_protocol::Extensions::new(),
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
                cache_write_hint: mpx_protocol::CacheWriteHint::default(),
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
    async fn list_sessions_and_list_requests_render_tsv_and_terminal_tables() {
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

        let mut req_tsv = Vec::new();
        list_requests(&store, &mut req_tsv, false).await.unwrap();
        let req_tsv = String::from_utf8(req_tsv).unwrap();
        let req_lines: Vec<_> = req_tsv.lines().collect();
        assert_eq!(
            req_lines[0],
            "SESSION ID\tREQUEST ID\tPROTOCOL\tOPERATION\tMODEL\tSTATUS\tOUTCOME\tDURATION (ms)"
        );
        assert_eq!(
            req_lines[1],
            "sess-b\treq-2\tresponses\tgenerate\t-\t200\tcomplete\t42"
        );
        assert_eq!(
            req_lines[2],
            "sess-a\treq-1\tresponses\tgenerate\tgpt-5\t200\tcomplete\t42"
        );

        let mut req_tty = Vec::new();
        list_requests(&store, &mut req_tty, true).await.unwrap();
        let req_tty = String::from_utf8(req_tty).unwrap();
        assert_eq!(req_tty.lines().count(), 4);
        assert!(req_tty.lines().nth(1).unwrap().contains("----------"));
    }

    #[test]
    fn stage_and_publish_directory_publishes_atomically_and_rejects_existing_target() {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("export");
        let staged = stage_directory(&destination, ".mpx-test-").unwrap();
        fs::write(staged.path().join("data.txt"), b"hello").unwrap();
        publish_directory(&staged, &destination).unwrap();
        assert_eq!(fs::read(destination.join("data.txt")).unwrap(), b"hello");

        assert!(stage_directory(&destination, ".mpx-test-").is_err());
    }

}
