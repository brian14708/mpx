use std::{
    collections::BTreeMap,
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

use crate::{ExportFormat, OWNER, TraceAction, create_private_dir, invalid};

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
            session_id,
            path,
            format,
            output,
        } => {
            let id = session_id.trim();
            if id.contains(',') || id.eq_ignore_ascii_case("all") || id == "*" {
                return Err(invalid("specify one session ID from 'mpx trace list'"));
            }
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
            }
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

pub(crate) struct AtifV2Session {
    conversation: Conversation,
    enrichment: BTreeMap<String, mpx_atif::v2::CallMetricsEnrichment>,
    extensions: Vec<mpx_atif::v2::ExtensionRecord>,
}

impl AtifV2Session {
    #[allow(clippy::too_many_lines)]
    pub(crate) async fn load(store: &Sqlite, session_id: &str) -> mpx_store::Result<Option<Self>> {
        let key = ConversationKey {
            owner: OWNER.to_owned(),
            conversation: session_id.to_owned(),
        };
        let conversation = store.conversation(&key).await?;
        if conversation.transcript.tips().len() == 0 {
            return Ok(None);
        }

        let mut enrichment = BTreeMap::<String, mpx_atif::v2::CallMetricsEnrichment>::new();
        for (call_id, nanos) in store.conversation_call_timestamps(&key).await? {
            if nanos != 0
                && conversation
                    .transcript
                    .snapshot()
                    .call_path(&call_id)
                    .is_some()
            {
                enrichment.insert(
                    call_id,
                    mpx_atif::v2::CallMetricsEnrichment::builder()
                        .started_at_ns(nanos)
                        .observed_at_ns(nanos)
                        .build(),
                );
            }
        }

        // Enrich with RequestLog latency, TTFT, provider, and cost metadata when available.
        let mut cursor = None;
        loop {
            let query = RequestQuery {
                conversation: Some(key.clone()),
                cursor,
                limit: 1_000,
                ..RequestQuery::default()
            };
            let Ok(requests) = store.requests(OWNER, query).await else {
                break;
            };
            let Some(last) = requests.last() else {
                break;
            };
            let next_cursor = Cursor {
                started_at: last.event.started_at,
                request_id: last.request_id.clone(),
            };
            let page_len = requests.len();
            for req in requests {
                let entry = if let Some(existing) = enrichment.get_mut(&req.request_id) {
                    existing
                } else if conversation
                    .transcript
                    .snapshot()
                    .call_path(&req.request_id)
                    .is_some()
                {
                    enrichment.entry(req.request_id.clone()).or_default()
                } else {
                    continue;
                };
                if req.event.started_at != 0 {
                    entry.started_at_ns = Some(req.event.started_at);
                }
                if req.event.observed_at != 0 {
                    entry.observed_at_ns = Some(req.event.observed_at);
                }
                if req.event.duration_ns != 0 {
                    entry.duration_ns = Some(req.event.duration_ns);
                }
                entry.time_to_first_token_ns = req.event.time_to_first_token_ns;
                entry.provider.clone_from(&req.event.provider);
                entry.request_id = Some(req.request_id.clone());
                if let Some(cost) = &req.event.cost
                    && cost.partial == 0
                    && cost.unavailable == 0
                    && let Some(units) = cost.units
                {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        entry.cost_usd = Some((units as f64) / 1_000_000_000.0);
                    }
                    entry.cost_source = cost.source.map(|s| match s {
                        mpx_store::CostSource::Reported => "reported".to_owned(),
                        mpx_store::CostSource::Estimated | _ => "estimated".to_owned(),
                    });
                }
            }
            if page_len < 1_000 {
                break;
            }
            cursor = Some(next_cursor);
        }

        let stored_exts = store.extensions(&key, None, None).await.unwrap_or_default();
        let extensions = stored_exts
            .into_iter()
            .map(|ext| {
                mpx_atif::v2::ExtensionRecord::builder()
                    .session_id(session_id.to_owned())
                    .extension(
                        mpx_atif::v2::ExtensionPayload::builder()
                            .namespace(ext.namespace)
                            .data(ext.data)
                            .build(),
                    )
                    .build()
            })
            .collect();

        Ok(Some(Self {
            conversation,
            enrichment,
            extensions,
        }))
    }

    pub(crate) fn as_input(&self) -> mpx_atif::v2::SessionInput<'_> {
        mpx_atif::v2::SessionInput {
            graph: &self.conversation.transcript,
            call_enrichment: &self.enrichment,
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
    let doc = mpx_atif::v2::project_session_events(
        &[session.as_input()],
        &mpx_atif::v2::EventsOptions::default(),
    )?;
    if let Some(path) = output {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut staged = tempfile::NamedTempFile::new_in(parent)?;
        mpx_atif::v2::write_events_jsonl(&doc, &mut staged)?;
        staged.persist_noclobber(path)?;
    } else {
        mpx_atif::v2::write_events_jsonl(&doc, writer)?;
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
    let options = mpx_atif::v2::ProjectOptions::builder()
        .truncation(mpx_atif::v2::TruncationConfig {
            offload_blobs: output.is_some(),
            ..mpx_atif::v2::TruncationConfig::default()
        })
        .build();
    let (doc, blobs) = mpx_atif::v2::project_sessions(&[session.as_input()], &options)?;
    if let Some(path) = output {
        let events = mpx_atif::v2::project_session_events(
            &[session.as_input()],
            &mpx_atif::v2::EventsOptions::default(),
        )?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut staged = tempfile::NamedTempFile::new_in(parent)?;
        mpx_atif::v2::write_archive_tar_zst(&doc, &blobs, Some(&events), &mut staged)?;
        staged.persist_noclobber(path)?;
    } else {
        mpx_atif::v2::write_trajectories_jsonl(&doc, writer)?;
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
}
