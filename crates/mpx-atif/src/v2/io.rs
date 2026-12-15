//! NDJSON streaming I/O (`.atif.jsonl`, `.atif-e.jsonl`) and `.atif.tar.zst` archive packaging.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    io::{self, BufRead, BufReader, Cursor, Read, Write},
};

use flate2::read::MultiGzDecoder;

use crate::{Error, Result};

use super::{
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
/// Emits records in canonical RFC 0004 order:
/// 1. Line 1 `meta` record
/// 2. `session` records
/// 3. Each `trajectory` record followed immediately by its ascending `step` records
/// 4. Pass-through `extension` records
///
/// # Errors
/// Returns an error if serialization or writing fails.
pub fn write_trajectories_jsonl(
    doc: &AtifTrajectoriesDocument,
    writer: &mut impl Write,
) -> Result<()> {
    write_record(
        writer,
        &AtifRecord::Meta {
            meta: doc.meta.clone(),
        },
    )?;
    for session in &doc.sessions {
        write_record(
            writer,
            &AtifRecord::Session {
                session_id: session.session_id.clone(),
                session: session.session.clone(),
            },
        )?;
    }
    for entry in &doc.trajectories {
        write_record(
            writer,
            &AtifRecord::Trajectory {
                session_id: entry.session_id.clone(),
                trajectory_id: entry.trajectory_id.clone(),
                trajectory: entry.trajectory.clone(),
            },
        )?;
        for step in &entry.steps {
            write_record(
                writer,
                &AtifRecord::Step {
                    session_id: entry.session_id.clone(),
                    trajectory_id: entry.trajectory_id.clone(),
                    step: step.clone(),
                },
            )?;
        }
    }
    for ext in &doc.extensions {
        write_record(
            writer,
            &AtifRecord::Extension {
                session_id: ext.session_id.clone(),
                trajectory_id: ext.trajectory_id.clone(),
                extension: ext.extension.clone(),
            },
        )?;
    }
    Ok(())
}

/// Writes an `events` document as ATIF v2.0 NDJSON (`.atif-e.jsonl`).
///
/// # Errors
/// Returns an error if serialization or writing fails.
pub fn write_events_jsonl(doc: &AtifEventsDocument, writer: &mut impl Write) -> Result<()> {
    write_record(
        writer,
        &AtifRecord::Meta {
            meta: doc.meta.clone(),
        },
    )?;
    for event in &doc.events {
        write_record(
            writer,
            &AtifRecord::Event {
                session_id: event.session_id.clone(),
                trajectory_id: event.trajectory_id.clone(),
                event: Box::new(event.event.clone()),
            },
        )?;
    }
    for ext in &doc.extensions {
        write_record(
            writer,
            &AtifRecord::Extension {
                session_id: ext.session_id.clone(),
                trajectory_id: ext.trajectory_id.clone(),
                extension: ext.extension.clone(),
            },
        )?;
    }
    Ok(())
}

fn write_record(writer: &mut impl Write, record: &AtifRecord) -> Result<()> {
    serde_json::to_writer(&mut *writer, record)?;
    writer.write_all(b"\n")?;
    Ok(())
}

/// Reads an ATIF v2.0 `trajectories` NDJSON stream (with transparent `.zst`/`.gz` decompression).
///
/// # Errors
/// Returns an error if the stream is not an `ATIF-v2.x` `trajectories` document or contains
/// malformed records.
#[allow(clippy::too_many_lines)]
pub fn read_trajectories_jsonl(reader: impl Read) -> Result<AtifTrajectoriesDocument> {
    let mut buf = BufReader::new(auto_decompress(reader)?);
    let mut line = String::new();
    let mut meta: Option<DocumentMeta> = None;
    let mut sessions = Vec::new();
    let mut trajectories = Vec::<TrajectoryWithSteps>::new();
    let mut traj_index = HashMap::<String, usize>::new();
    let mut extensions = Vec::new();

    loop {
        line.clear();
        if buf.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str(trimmed)? {
            AtifRecord::Unknown => {}
            AtifRecord::Meta { meta: header } => {
                if meta.is_some() {
                    return Err(Error::Invalid(
                        "duplicate meta record in trajectories document".to_owned(),
                    ));
                }
                validate_schema_version(&header.schema_version)?;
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
    Ok(AtifTrajectoriesDocument::builder()
        .meta(meta)
        .sessions(sessions)
        .trajectories(trajectories)
        .extensions(extensions)
        .build())
}

/// Reads an ATIF v2.0 `events` NDJSON stream (`.atif-e.jsonl`).
///
/// Tolerates partial final lines (crash writes), repeated compatible `meta` lines,
/// headerless streams, and transparent `.zst`/`.gz` decompression.
///
/// # Errors
/// Returns an error if a non-final line is malformed or the header declares a non-`events` type.
pub fn read_events_jsonl(reader: impl Read) -> Result<AtifEventsDocument> {
    let mut buf = BufReader::new(auto_decompress(reader)?);
    let mut meta: Option<DocumentMeta> = None;
    let mut events = Vec::new();
    let mut extensions = Vec::new();
    let mut line = String::new();
    let mut peek = String::new();

    loop {
        line.clear();
        if buf.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = match serde_json::from_str(trimmed) {
            Ok(record) => record,
            Err(err) => {
                // Crash-tolerant reader: ignore an unterminated/unparseable final line,
                // but reject malformed lines that are followed by more data.
                let mut has_more = false;
                loop {
                    peek.clear();
                    if buf.read_line(&mut peek)? == 0 {
                        break;
                    }
                    if !peek.trim().is_empty() {
                        has_more = true;
                        break;
                    }
                }
                if has_more {
                    return Err(err.into());
                }
                break;
            }
        };
        match parsed {
            AtifRecord::Meta { meta: header } => {
                validate_schema_version(&header.schema_version)?;
                if header.document_type != DocumentType::Events {
                    return Err(Error::Invalid(
                        "expected document_type \"events\"".to_owned(),
                    ));
                }
                if meta.is_none() {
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
    Ok(AtifEventsDocument::builder()
        .meta(meta)
        .events(events)
        .extensions(extensions)
        .build())
}

fn validate_schema_version(version: &str) -> Result<()> {
    if version.starts_with("ATIF-v2.") {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "unsupported ATIF schema_version: {version}"
        )))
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
/// Returns an error if encoding, compression, or writing fails.
pub fn write_archive_tar_zst(
    doc: &AtifTrajectoriesDocument,
    blobs: &[OffloadedBlob],
    events: Option<&AtifEventsDocument>,
    writer: impl Write,
) -> Result<()> {
    let mut archive = tar::Builder::new(zstd::stream::write::Encoder::new(writer, 3)?);

    // Entry 1 (MUST be first per RFC 0004): atif.jsonl
    let mut atif_bytes = Vec::new();
    write_trajectories_jsonl(doc, &mut atif_bytes)?;
    write_ustar_entry(&mut archive, "atif.jsonl", &atif_bytes)?;

    if let Some(events_doc) = events {
        let mut events_bytes = Vec::new();
        write_events_jsonl(events_doc, &mut events_bytes)?;
        write_ustar_entry(&mut archive, "atif-e.jsonl", &events_bytes)?;
    }

    let mut written_paths = BTreeSet::new();
    for blob in blobs {
        if written_paths.insert(blob.archive_path.as_str()) {
            write_ustar_entry(&mut archive, &blob.archive_path, &blob.bytes)?;
        }
    }

    archive.into_inner()?.finish()?;
    Ok(())
}

/// Reads and validates a `.atif.tar.zst` archive, rejecting unsafe paths, symlinks,
/// hardlinks, and device nodes per RFC 0004.
///
/// # Errors
/// Returns an error if the archive is malformed, contains unsafe entries, or is missing
/// `atif.jsonl`.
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
            "atif-e.jsonl" if events.is_none() => events = Some(read_events_jsonl(entry)?),
            "atif.jsonl" | "atif-e.jsonl" => {
                return Err(Error::Invalid(format!("duplicate archive entry: {path}")));
            }
            _ => {
                let mut bytes = Vec::new();
                entry.read_to_end(&mut bytes)?;
                if blobs.insert(path, bytes).is_some() {
                    return Err(Error::Invalid("duplicate blob entry".to_owned()));
                }
            }
        }
    }
    Ok(ArchiveContents {
        trajectories: trajectories
            .ok_or_else(|| Error::Invalid("archive missing atif.jsonl".to_owned()))?,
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
