use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self, IsTerminal as _, Seek as _, Write},
    os::unix::fs::OpenOptionsExt as _,
    path::{Path, PathBuf},
};

use mpx_protocol::BoxError;
use mpx_store::{Cursor, ReadLimits, RequestQuery, Sqlite, StoreBackend};
use serde_json::{Value, json};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

use crate::{ExportFormat, OWNER, TraceAction, create_private_dir, invalid};

mod web;

pub(crate) fn create(path: Option<PathBuf>) -> Result<(PathBuf, Sqlite), BoxError> {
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
    let database = Sqlite::open(&path)?;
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
        TraceAction::List { path } => list_sessions(&open(path)?, &mut writer, terminal).await?,
        TraceAction::Requests { path } => {
            list_requests(&open(path)?, &mut writer, terminal).await?;
        }
        TraceAction::Export {
            scope,
            path,
            format,
            output,
        } => {
            let all = scope == "all";
            let mut sessions = Vec::new();
            if !all {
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
            let store = open(path)?;
            match format.unwrap_or(if all {
                ExportFormat::Parquet
            } else {
                ExportFormat::Atif
            }) {
                ExportFormat::Atif => {
                    if output.is_some() {
                        return Err(invalid("ATIF exports write to stdout"));
                    }
                    export_atif(&store, &mut writer, &sessions).await?;
                }
                ExportFormat::Parquet => {
                    let output = output.unwrap_or_else(|| PathBuf::from("trace-parquet"));
                    return export_parquet(&store, &output, &sessions).await;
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

fn open(path: Option<PathBuf>) -> Result<Sqlite, BoxError> {
    Ok(Sqlite::open_read_only(path.map_or_else(default_path, Ok)?)?)
}

async fn export_parquet(store: &Sqlite, output: &Path, sessions: &[&str]) -> Result<(), BoxError> {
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
    let staged = tempfile::Builder::new()
        .prefix(".mpx-parquet-")
        .tempdir_in(parent)?;
    if sessions.is_empty() {
        store.export_parquet(staged.path()).await?;
    } else {
        store
            .export_sessions_parquet(staged.path(), OWNER, sessions)
            .await?;
    }
    // Claim the destination so concurrent exporters cannot replace one another's archive.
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
    // Do not emit partial JSONL if projection of a later session fails.
    let mut staged = io::BufWriter::new(tempfile::tempfile()?);
    let limits = ReadLimits {
        rows: usize::MAX,
        bytes: usize::MAX,
    };
    let mut selected = Vec::new();
    if sessions.is_empty() {
        let mut cursor = None;
        loop {
            let page = store.conversations(OWNER, cursor, 0).await?;
            cursor = page.last().cloned();
            if cursor.is_none() {
                break;
            }
            selected.extend(page.into_iter().map(|entry| entry.key.conversation));
        }
    }
    for session_id in sessions
        .iter()
        .copied()
        .chain(selected.iter().map(String::as_str))
    {
        let mut trajectories =
            if let Some(key) = store.session_conversation(OWNER, session_id).await? {
                store
                    .conversation(&key, limits)
                    .await?
                    .atif_trajectories(limits)?
            } else {
                Vec::new()
            };
        if trajectories.is_empty() && !sessions.is_empty() {
            return Err(invalid(format!(
                "no captured conversation transcript for session {session_id}"
            )));
        }
        add_atif_timestamps(store, session_id, &mut trajectories).await?;
        for trajectory in trajectories {
            serde_json::to_writer(&mut staged, &trajectory)?;
            writeln!(staged)?;
        }
    }
    let mut staged = staged
        .into_inner()
        .map_err(io::IntoInnerError::into_error)?;
    staged.rewind()?;
    io::copy(&mut staged, writer)?;
    Ok(())
}

fn format_timestamp(nanos: u64) -> Result<String, time::Error> {
    Ok(OffsetDateTime::from_unix_timestamp_nanos(i128::from(nanos))?.format(&Rfc3339)?)
}

async fn add_atif_timestamps(
    store: &Sqlite,
    session_id: &str,
    trajectories: &mut [Value],
) -> Result<(), BoxError> {
    let mut by_call = HashMap::<String, Vec<&mut Value>>::new();
    for trajectory in trajectories {
        for step in trajectory["steps"].as_array_mut().into_iter().flatten() {
            if let Some(id) = step.pointer("/extra/mpx/call_id").and_then(Value::as_str) {
                by_call.entry(id.to_owned()).or_default().push(step);
            }
        }
    }
    let mut query = RequestQuery {
        session_id: Some(session_id.to_owned()),
        limit: 1_000,
        ..RequestQuery::default()
    };
    while !by_call.is_empty() {
        let page = store.request_summaries(OWNER, query.clone()).await?;
        let Some(last) = page.last() else { break };
        for row in &page {
            if let Some(steps) = by_call.remove(&row.request_id)
                && row.observed_at != 0
            {
                let timestamp = json!(format_timestamp(row.observed_at)?);
                for step in steps {
                    step["timestamp"] = timestamp.clone();
                }
            }
        }
        query.cursor = Some(Cursor {
            started_at: last.started_at,
            request_id: last.request_id.clone(),
        });
    }
    Ok(())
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
