//! NDJSON streaming I/O (`.atif.jsonl`, `.atif-e.jsonl`) and `.atif.tar.zst` archive packaging.

use std::{
    collections::{BTreeMap, HashMap},
    io::{self, BufRead, BufReader, Cursor, Read, Write},
};

use flate2::read::MultiGzDecoder;
use mpx_model::BlobReference;
use serde::{Serialize, Serializer as _, ser::SerializeMap as _};
use serde_json::{Map, Value};

use crate::{Error, Result};

use super::{
    archive::{self, Payloads},
    truncate::OffloadedBlob,
    wire::{
        AtifEventsDocument, AtifRecord, AtifTrajectoriesDocument, DocumentMeta, DocumentType,
        EventRecord, ExtensionRecord, SCHEMA_VERSION, SessionRecord, TrajectoryWithSteps,
    },
};

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
const GZIP_MAGIC: [u8; 2] = [0x1F, 0x8B];

/// Contents decoded from a `.atif.tar.zst` archive.
#[derive(Debug, Clone, PartialEq)]
pub struct ArchiveContents {
    /// Consolidated `trajectories` document from `atif.jsonl`.
    pub trajectories: AtifTrajectoriesDocument,
    /// Optional raw `events` document from `atif-e.jsonl`.
    pub events: Option<AtifEventsDocument>,
    /// Offloaded blobs keyed by archive path (e.g. `blobs/sha256/<2-hex>/<64-hex>`).
    pub blobs: BTreeMap<String, Vec<u8>>,
}

/// Writes a consolidated `trajectories` document as ATIF v2.0 NDJSON.
///
/// Emits records in canonical ATIF v2.0 order:
/// 1. Line 1 `meta` record
/// 2. `session` records
/// 3. Each `trajectory` record followed immediately by its ascending `step` records
/// 4. Pass-through `extension` records
///
/// # Errors
/// Returns an error for unsupported schema versions, edits to opaque future-minor
/// records, serialization failures, or I/O failures.
pub fn write_trajectories_jsonl(
    doc: &AtifTrajectoriesDocument,
    writer: &mut impl Write,
) -> Result<()> {
    if let Some(rows) = &doc.future_rows {
        return rows.write(writer, |out| trajectory_records(doc, out));
    }
    if future_version(&doc.meta.schema_version)? {
        return Err(Error::Invalid(
            "future schema versions require original wire records".into(),
        ));
    }
    trajectory_records(doc, &mut Output::Write(writer))
}

fn trajectory_records(doc: &AtifTrajectoriesDocument, out: &mut Output<'_>) -> Result<()> {
    out.record("meta", None, None, &doc.meta)?;
    for session in &doc.sessions {
        out.record("session", Some(&session.session_id), None, &session.session)?;
    }
    for entry in &doc.trajectories {
        let session = entry.session_id.as_deref();
        let trajectory = Some(entry.trajectory_id.as_str());
        out.record("trajectory", session, trajectory, &entry.trajectory)?;
        for step in &entry.steps {
            out.record("step", session, trajectory, step)?;
        }
    }
    write_extensions(out, &doc.extensions)
}

/// Writes an `events` document as ATIF v2.0 NDJSON (`.atif-e.jsonl`).
///
/// # Errors
/// Returns an error for unsupported schema versions, edits to opaque future-minor
/// records, serialization failures, or I/O failures.
pub fn write_events_jsonl(doc: &AtifEventsDocument, writer: &mut impl Write) -> Result<()> {
    if let Some(rows) = &doc.future_rows {
        return rows.write(writer, |out| event_records(doc, out));
    }
    if future_version(&doc.meta.schema_version)? {
        return Err(Error::Invalid(
            "future schema versions require original wire records".into(),
        ));
    }
    event_records(doc, &mut Output::Write(writer))
}

fn event_records(doc: &AtifEventsDocument, out: &mut Output<'_>) -> Result<()> {
    out.record("meta", None, None, &doc.meta)?;
    for event in &doc.events {
        out.record(
            "event",
            event.session_id.as_deref(),
            event.trajectory_id.as_deref(),
            &event.event,
        )?;
    }
    write_extensions(out, &doc.extensions)
}

fn write_extensions(out: &mut Output<'_>, extensions: &[ExtensionRecord]) -> Result<()> {
    for ext in extensions {
        out.record(
            "extension",
            ext.session_id.as_deref(),
            ext.trajectory_id.as_deref(),
            &ext.extension,
        )?;
    }
    Ok(())
}

enum Output<'a> {
    Write(&'a mut dyn Write),
    Collect(&'a mut Vec<Value>),
}

impl Output<'_> {
    fn record(
        &mut self,
        kind: &str,
        session_id: Option<&str>,
        trajectory_id: Option<&str>,
        payload: &impl Serialize,
    ) -> Result<()> {
        match self {
            Self::Write(writer) => {
                let mut serializer = serde_json::Serializer::new(&mut **writer);
                let mut record = serializer.serialize_map(None)?;
                record.serialize_entry("type", kind)?;
                if let Some(id) = session_id {
                    record.serialize_entry("session_id", id)?;
                }
                if let Some(id) = trajectory_id {
                    record.serialize_entry("trajectory_id", id)?;
                }
                record.serialize_entry(kind, payload)?;
                record.end()?;
                writer.write_all(b"\n")?;
            }
            Self::Collect(rows) => {
                let mut record = Map::new();
                record.insert("type".into(), Value::String(kind.into()));
                if let Some(id) = session_id {
                    record.insert("session_id".into(), Value::String(id.into()));
                }
                if let Some(id) = trajectory_id {
                    record.insert("trajectory_id".into(), Value::String(id.into()));
                }
                record.insert(kind.into(), serde_json::to_value(payload)?);
                rows.push(Value::Object(record));
            }
        }
        Ok(())
    }
}

fn write_row(writer: &mut dyn Write, row: &Value) -> Result<()> {
    serde_json::to_writer(&mut *writer, row)?;
    writer.write_all(b"\n")?;
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct FutureRows {
    raw: Vec<Value>,
    view: Vec<Value>,
}

impl FutureRows {
    fn keep(raw: Vec<Value>, collect: impl FnOnce(&mut Output<'_>) -> Result<()>) -> Result<Self> {
        let mut view = Vec::with_capacity(raw.len());
        collect(&mut Output::Collect(&mut view))?;
        Ok(Self { raw, view })
    }

    fn write(
        &self,
        writer: &mut dyn Write,
        collect: impl FnOnce(&mut Output<'_>) -> Result<()>,
    ) -> Result<()> {
        let mut view = Vec::with_capacity(self.view.len());
        collect(&mut Output::Collect(&mut view))?;
        if self.view != view {
            return Err(Error::Invalid(
                "cannot edit opaque future-minor records".into(),
            ));
        }
        for row in &self.raw {
            write_row(writer, row)?;
        }
        Ok(())
    }
}

fn future_version(version: &str) -> Result<bool> {
    let minor = version
        .strip_prefix("ATIF-v2.")
        .filter(|minor| {
            !minor.is_empty()
                && minor.bytes().all(|byte| byte.is_ascii_digit())
                && (*minor == "0" || !minor.starts_with('0'))
        })
        .ok_or_else(|| Error::Invalid(format!("unsupported ATIF schema_version: {version}")))?;
    Ok(minor != "0")
}

fn parse_record(
    row: Value,
    future: &mut Option<Vec<Value>>,
    kind: DocumentType,
) -> Result<AtifRecord> {
    if row["type"] == "meta"
        && future.is_none()
        && let Some(version) = row["meta"]["schema_version"].as_str()
        && future_version(version)?
    {
        *future = Some(Vec::new());
    }
    let forwarded = match kind {
        DocumentType::Events => {
            matches!(row["type"].as_str(), Some("meta" | "event" | "extension"))
        }
        DocumentType::Trajectories => matches!(
            row["type"].as_str(),
            Some("meta" | "session" | "trajectory" | "step" | "extension")
        ),
    };
    if let Some(rows) = future
        && forwarded
    {
        rows.push(row.clone());
        if row["type"] != "meta" {
            return Ok(serde_json::from_value(row).unwrap_or(AtifRecord::Unknown));
        }
    }
    Ok(serde_json::from_value(row)?)
}

/// Reads an ATIF v2.0 `trajectories` NDJSON stream (with transparent `.zst`/`.gz` decompression).
///
/// # Errors
/// Returns an error if the stream is not an `ATIF-v2.x` `trajectories` document or contains
/// malformed records.
#[expect(
    clippy::too_many_lines,
    reason = "trajectory reading assembles grouped and interleaved records in one pass"
)]
pub fn read_trajectories_jsonl(reader: impl Read) -> Result<AtifTrajectoriesDocument> {
    let mut buf = BufReader::new(auto_decompress(reader)?);
    let mut line = String::new();
    let mut meta: Option<DocumentMeta> = None;
    let mut sessions = Vec::new();
    let mut trajectories = Vec::<TrajectoryWithSteps>::new();
    let mut traj_index = HashMap::<String, usize>::new();
    let mut extensions = Vec::new();
    let mut future = None;

    loop {
        line.clear();
        if buf.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row = serde_json::from_str::<Value>(trimmed)?;
        match parse_record(row, &mut future, DocumentType::Trajectories)? {
            AtifRecord::Unknown => {}
            AtifRecord::Meta { meta: header } => {
                if meta.is_some() {
                    return Err(Error::Invalid(
                        "duplicate meta record in trajectories document".to_owned(),
                    ));
                }
                future_version(&header.schema_version)?;
                if header.document_type != DocumentType::Trajectories {
                    return Err(Error::Invalid(
                        "expected document_type \"trajectories\"".to_owned(),
                    ));
                }
                meta = Some(header);
            }
            _ if meta.is_none() => {
                return Err(Error::Invalid(
                    "line 1 of trajectories document must be a meta record".to_owned(),
                ));
            }
            AtifRecord::Session {
                session_id,
                session,
            } => {
                sessions.push(
                    SessionRecord::builder()
                        .session_id(session_id)
                        .session(session)
                        .build(),
                );
            }
            AtifRecord::Trajectory {
                session_id,
                trajectory_id,
                trajectory,
            } => {
                if traj_index.contains_key(&trajectory_id) {
                    return Err(Error::Invalid(format!(
                        "duplicate trajectory_id in trajectories document: {trajectory_id}"
                    )));
                }
                let idx = trajectories.len();
                traj_index.insert(trajectory_id.clone(), idx);
                trajectories.push(
                    TrajectoryWithSteps::builder()
                        .maybe_session_id(session_id)
                        .trajectory_id(trajectory_id)
                        .trajectory(trajectory)
                        .build(),
                );
            }
            AtifRecord::Step {
                trajectory_id,
                step,
                session_id,
            } => {
                let Some(&idx) = traj_index.get(&trajectory_id) else {
                    return Err(Error::Invalid(format!(
                        "step precedes trajectory header for {trajectory_id}"
                    )));
                };
                let parent = &mut trajectories[idx];
                if session_id.is_some() && session_id != parent.session_id {
                    return Err(Error::Invalid(format!(
                        "step session_id does not match trajectory {trajectory_id}"
                    )));
                }
                parent.steps.push(step);
            }
            AtifRecord::Extension {
                session_id,
                trajectory_id,
                extension,
            } => {
                extensions.push(
                    ExtensionRecord::builder()
                        .maybe_session_id(session_id)
                        .maybe_trajectory_id(trajectory_id)
                        .extension(extension)
                        .build(),
                );
            }
            AtifRecord::Event { .. } => {
                return Err(Error::Invalid(
                    "unexpected event record in trajectories document".to_owned(),
                ));
            }
        }
    }

    let meta = meta.ok_or_else(|| Error::Invalid("missing line-1 meta record".to_owned()))?;
    let mut doc = AtifTrajectoriesDocument::builder()
        .meta(meta)
        .sessions(sessions)
        .trajectories(trajectories)
        .extensions(extensions)
        .build();
    doc.validate_extension_targets()?;
    if let Some(rows) = future {
        doc.future_rows = Some(FutureRows::keep(rows, |out| trajectory_records(&doc, out))?);
    }
    Ok(doc)
}

/// Reads an ATIF v2.0 `events` NDJSON stream (`.atif-e.jsonl`).
///
/// Tolerates partial final lines (crash writes), repeated same-version `meta` lines,
/// headerless streams, and transparent `.zst`/`.gz` decompression.
///
/// # Errors
/// Rejects malformed records, including complete but invalid final records.
/// Only a truncated JSON value at the end of the stream is recoverable.
/// Use [`read_events_jsonl_strict`] for a finalized file.
pub fn read_events_jsonl(reader: impl Read) -> Result<AtifEventsDocument> {
    read_events(reader, true)
}

/// Read a finalized events file, requiring the last JSON value to be complete.
/// As with [`read_events_jsonl`], a trailing newline is optional.
///
/// # Errors
/// Rejects malformed and truncated records, including a torn final row.
pub fn read_events_jsonl_strict(reader: impl Read) -> Result<AtifEventsDocument> {
    read_events(reader, false)
}

fn read_events(reader: impl Read, recover_final_line: bool) -> Result<AtifEventsDocument> {
    let mut buf = BufReader::new(auto_decompress(reader)?);
    let mut meta: Option<DocumentMeta> = None;
    let mut events = Vec::new();
    let mut extensions = Vec::new();
    let mut line = Vec::new();
    let mut peek = String::new();
    let mut future = None;

    loop {
        line.clear();
        if buf.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        // A crash can split a UTF-8 code point inside the final JSON string.
        // Only tolerate an incomplete suffix if the JSON itself is unfinished.
        let trimmed = match std::str::from_utf8(&line) {
            Ok(text) => text.trim(),
            Err(err)
                if recover_final_line
                    && err.error_len().is_none()
                    && serde_json::from_slice::<Value>(&line).is_err_and(|e| e.is_eof()) =>
            {
                break;
            }
            Err(err) => return Err(io::Error::new(io::ErrorKind::InvalidData, err).into()),
        };
        if trimmed.is_empty() {
            continue;
        }
        let row = match serde_json::from_str::<Value>(trimmed) {
            Ok(record) => record,
            Err(err)
                if recover_final_line && err.is_eof() && only_blank_lines(&mut buf, &mut peek)? =>
            {
                break;
            }
            Err(err) => return Err(err.into()),
        };
        match parse_record(row, &mut future, DocumentType::Events)? {
            AtifRecord::Meta { meta: header } => {
                future_version(&header.schema_version)?;
                if header.document_type != DocumentType::Events {
                    return Err(Error::Invalid(
                        "expected document_type \"events\"".to_owned(),
                    ));
                }
                // Headerless events use the current schema. Starting opaque
                // forwarding mid-stream would drop all preceding rows on write.
                if let Some(previous) = &meta {
                    if header.schema_version != previous.schema_version {
                        return Err(Error::Invalid("conflicting event schema versions".into()));
                    }
                } else {
                    if future.is_some() && (!events.is_empty() || !extensions.is_empty()) {
                        return Err(Error::Invalid(
                            "future schema after headerless events".into(),
                        ));
                    }
                    meta = Some(header);
                }
            }
            AtifRecord::Event {
                session_id,
                trajectory_id,
                event,
            } => {
                events.push(
                    EventRecord::builder()
                        .maybe_session_id(session_id)
                        .maybe_trajectory_id(trajectory_id)
                        .event(*event)
                        .build(),
                );
            }
            AtifRecord::Extension {
                session_id,
                trajectory_id,
                extension,
            } => {
                extensions.push(
                    ExtensionRecord::builder()
                        .maybe_session_id(session_id)
                        .maybe_trajectory_id(trajectory_id)
                        .extension(extension)
                        .build(),
                );
            }
            _ => {}
        }
    }

    let meta = meta.unwrap_or_else(|| {
        DocumentMeta::builder()
            .schema_version(SCHEMA_VERSION)
            .document_type(DocumentType::Events)
            .build()
    });
    let mut doc = AtifEventsDocument::builder()
        .meta(meta)
        .events(events)
        .extensions(extensions)
        .build();
    if let Some(rows) = future {
        doc.future_rows = Some(FutureRows::keep(rows, |out| event_records(&doc, out))?);
    }
    Ok(doc)
}

fn only_blank_lines(reader: &mut impl BufRead, line: &mut String) -> io::Result<bool> {
    loop {
        line.clear();
        if reader.read_line(line)? == 0 {
            return Ok(true);
        }
        if !line.trim().is_empty() {
            return Ok(false);
        }
    }
}

type PrefixedReader<R> = io::Chain<io::Take<Cursor<[u8; 4]>>, R>;

enum AutoReader<R: Read> {
    Plain(PrefixedReader<R>),
    Gzip(MultiGzDecoder<PrefixedReader<R>>),
    Zstd(Box<zstd::stream::read::Decoder<'static, BufReader<PrefixedReader<R>>>>),
}

impl<R: Read> Read for AutoReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(r) => r.read(buf),
            Self::Gzip(r) => r.read(buf),
            Self::Zstd(r) => r.read(buf),
        }
    }
}

fn auto_decompress<R: Read>(mut reader: R) -> Result<AutoReader<R>> {
    let mut magic = [0_u8; 4];
    let mut n = 0;
    while n < magic.len() {
        let read = reader.read(&mut magic[n..])?;
        if read == 0 {
            break;
        }
        n += read;
    }
    let prefix = &magic[..n];
    let chained = Cursor::new(magic).take(n as u64).chain(reader);

    if prefix.starts_with(&ZSTD_MAGIC) {
        let decoder = zstd::stream::read::Decoder::new(chained)?;
        Ok(AutoReader::Zstd(Box::new(decoder)))
    } else if prefix.starts_with(&GZIP_MAGIC) {
        Ok(AutoReader::Gzip(MultiGzDecoder::new(chained)))
    } else {
        Ok(AutoReader::Plain(chained))
    }
}

/// Writes a portable `.atif.tar.zst` archive with `atif.jsonl` as the very first entry,
/// followed by optional `atif-e.jsonl` and deduplicated `blobs/sha256/<2-hex>/<64-hex>` entries.
///
/// # Errors
/// Returns an error if a local blob is missing, malformed or corrupt, or writing fails.
/// Use [`write_archive_tar_zst_with_resolver`] for stores with digest-only uploads.
pub fn write_archive_tar_zst(
    doc: &AtifTrajectoriesDocument,
    blobs: &[OffloadedBlob],
    events: Option<&AtifEventsDocument>,
    writer: impl Write,
) -> Result<()> {
    write_archive_tar_zst_with_resolver(doc, blobs, events, writer, |_| Ok(None))
}

/// Write an archive, resolving additional local SHA-256 references on demand.
///
/// The resolver receives a canonical digest URN once per missing payload across
/// both documents. Only one resolved payload needs to be held at a time.
/// External URLs and provider files remain external. Stage the output before
/// publishing it, since a resolver or write error may leave a partial archive.
///
/// # Errors
/// Returns an error for conflicting session IDs, missing or inconsistent
/// payloads, or I/O failures.
pub fn write_archive_tar_zst_with_resolver(
    doc: &AtifTrajectoriesDocument,
    blobs: &[OffloadedBlob],
    events: Option<&AtifEventsDocument>,
    writer: impl Write,
    mut resolve: impl FnMut(&str) -> Result<Option<Vec<u8>>>,
) -> Result<()> {
    let mut required = Payloads::collect(doc, events)?;
    let mut supplied = BTreeMap::new();
    for blob in blobs {
        let digest = archive::verify(&blob.archive_path, &blob.bytes)?;
        let urn = BlobReference::sha256_urn(&digest);
        if blob.digest_hex != urn["urn:sha256:".len()..]
            || blob.reference.digest.as_deref() != Some(urn.as_str())
            || blob.reference.uri.as_deref() != Some(&blob.archive_path)
        {
            return Err(Error::Invalid(
                "inconsistent offloaded blob metadata".into(),
            ));
        }
        required.require(&blob.reference)?;
        required.check_size(&digest, blob.bytes.len())?;
        supplied.insert(digest, blob);
    }
    required.check_relative(|_| None)?;
    let mut archive = tar::Builder::new(zstd::stream::write::Encoder::new(writer, 3)?);

    // ATIF v2.0 requires atif.jsonl to be the first archive entry.
    let mut atif_bytes = Vec::new();
    write_trajectories_jsonl(doc, &mut atif_bytes)?;
    write_ustar_entry(&mut archive, "atif.jsonl", &atif_bytes)?;

    if let Some(events_doc) = events {
        atif_bytes.clear();
        write_events_jsonl(events_doc, &mut atif_bytes)?;
        write_ustar_entry(&mut archive, "atif-e.jsonl", &atif_bytes)?;
    }

    for digest in required.digests() {
        if let Some(blob) = supplied.get(digest) {
            write_ustar_entry(&mut archive, &blob.archive_path, &blob.bytes)?;
            continue;
        }
        let bytes = resolve(&BlobReference::sha256_urn(digest))?
            .ok_or_else(|| Payloads::missing(digest))?;
        let name = BlobReference::sha256_path(digest);
        required.check_size(digest, bytes.len())?;
        archive::verify(&name, &bytes)?;
        write_ustar_entry(&mut archive, &name, &bytes)?;
    }

    archive.into_inner()?.finish()?;
    Ok(())
}

/// Reads and validates a `.atif.tar.zst` archive, rejecting unsafe paths, symlinks,
/// hardlinks, and device nodes as required by ATIF v2.0.
///
/// # Errors
/// Returns an error for malformed entries, inconsistent session IDs,
/// missing or corrupt local payloads, or a missing `atif.jsonl`.
pub fn read_archive_tar_zst(reader: impl Read) -> Result<ArchiveContents> {
    let decoder = zstd::stream::read::Decoder::new(reader)?;
    let mut archive = tar::Archive::new(decoder);
    let mut trajectories = None;
    let mut events = None;
    let mut blobs = BTreeMap::new();
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = String::from_utf8(entry.path_bytes().into_owned())
            .map_err(|_| Error::Invalid("non-UTF-8 tar entry name".to_owned()))?;
        validate_archive_path(&path)?;
        if trajectories.is_none() && path != "atif.jsonl" {
            return Err(Error::Invalid("atif.jsonl must be first".to_owned()));
        }
        let kind = entry.header().entry_type();
        if kind.is_dir() && trajectories.is_some() && path != "atif.jsonl" && path != "atif-e.jsonl"
        {
            continue;
        }
        if !kind.is_file() {
            return Err(Error::Invalid(format!("disallowed tar entry: {path}")));
        }
        match path.as_str() {
            "atif.jsonl" if trajectories.is_none() => {
                trajectories = Some(read_trajectories_jsonl(entry)?);
            }
            "atif-e.jsonl" if events.is_none() => events = Some(read_events_jsonl_strict(entry)?),
            "atif.jsonl" | "atif-e.jsonl" => {
                return Err(Error::Invalid(format!("duplicate archive entry: {path}")));
            }
            _ => {
                let mut bytes = Vec::new();
                entry.read_to_end(&mut bytes)?;
                if path.starts_with("blobs/") {
                    archive::verify(&path, &bytes)?;
                }
                if blobs.insert(path, bytes).is_some() {
                    return Err(Error::Invalid("duplicate blob entry".to_owned()));
                }
            }
        }
    }
    let trajectories =
        trajectories.ok_or_else(|| Error::Invalid("archive missing atif.jsonl".to_owned()))?;
    let required = Payloads::collect(&trajectories, events.as_ref())?;
    required.check_relative(|path| blobs.get(path).map(Vec::as_slice))?;
    for digest in required.digests() {
        let bytes = blobs
            .get(&BlobReference::sha256_path(digest))
            .ok_or_else(|| Payloads::missing(digest))?;
        required.check_size(digest, bytes.len())?;
    }
    Ok(ArchiveContents {
        trajectories,
        events,
        blobs,
    })
}

fn write_ustar_entry(
    archive: &mut tar::Builder<impl Write>,
    path: &str,
    data: &[u8],
) -> Result<()> {
    validate_archive_path(path)?;
    let mut header = tar::Header::new_ustar();
    header.set_mode(0o644);
    header.set_size(data.len() as u64);
    archive.append_data(&mut header, path, data)?;
    Ok(())
}

pub(super) fn archive_relative_path(uri: &str) -> Result<String> {
    let uri = uri.split(['?', '#']).next().unwrap_or_default();
    let decoded = percent_encoding::percent_decode_str(uri)
        .decode_utf8()
        .map_err(|_| Error::Invalid("invalid UTF-8 in archive-relative URI".into()))?;
    validate_archive_path(&decoded)?;
    let path = decoded
        .split('/')
        .filter(|part| !matches!(*part, "" | "."))
        .collect::<Vec<_>>()
        .join("/");
    if path.is_empty() {
        return Err(Error::Invalid(
            "archive-relative URI requires a file path".into(),
        ));
    }
    Ok(path)
}

fn validate_archive_path(path: &str) -> Result<()> {
    if path.is_empty() || path.starts_with('/') || path.contains('\0') {
        return Err(Error::Invalid(format!("unsafe archive path: {path}")));
    }
    for component in path.split('/') {
        if component == ".." {
            return Err(Error::Invalid(format!(
                "path traversal in archive path: {path}"
            )));
        }
    }
    Ok(())
}

/// Formats Unix nanoseconds as an RFC 3339 UTC timestamp (`...Z`).
///
/// # Errors
/// Returns an error if the timestamp is out of range.
pub fn format_timestamp_ns(nanos: u64) -> Result<String> {
    let dt = time::OffsetDateTime::from_unix_timestamp_nanos(i128::from(nanos))
        .map_err(|err| io::Error::other(err.to_string()))?;
    dt.format(&time::format_description::well_known::Rfc3339)
        .map_err(|err| Error::Io(io::Error::other(err.to_string())))
}

/// Parses an RFC 3339 timestamp into Unix nanoseconds.
#[must_use]
pub fn parse_timestamp_ns(ts: &str) -> Option<i128> {
    time::OffsetDateTime::parse(ts, &time::format_description::well_known::Rfc3339)
        .ok()
        .map(time::OffsetDateTime::unix_timestamp_nanos)
}
