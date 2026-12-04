use std::path::{Path, PathBuf};

use rusqlite::{Connection, Row, params_from_iter};
use serde::Deserialize;
use serde_json::value::RawValue;

use super::{Sqlite, graph::TranscriptDecoder, read_logs, read_size, run, time};
use crate::{
    CallHeader, CallOutcome, CallTokens, ConversationKey, Error, MessageNode, Result, key_part,
    parquet::ArchiveWriter,
};

const SELECTED_SCOPES: &str = "SELECT scope FROM conversations WHERE owner = ?1 AND conversation IN (SELECT value FROM json_each(?2))";

struct Selection {
    owner: String,
    sessions: String,
}

#[derive(Deserialize)]
struct ExportCall<'a> {
    header: CallHeader,
    #[serde(borrow)]
    envelope: ExportEnvelope<'a>,
}

#[derive(Deserialize)]
struct ExportEnvelope<'a> {
    user_agent: Option<String>,
    #[serde(borrow)]
    request: &'a RawValue,
    outcome: CallOutcome,
    tokens: Option<CallTokens>,
}

impl Sqlite {
    /// Export one committed snapshot to a standalone MPX Parquet archive.
    /// The output directory must already exist.
    ///
    /// # Errors
    /// Returns an error if the snapshot cannot be read or an archive table cannot be written.
    pub async fn export_parquet(&self, output: impl AsRef<Path>) -> Result<()> {
        self.export_parquet_snapshot(output.as_ref().to_path_buf(), None)
            .await
    }

    /// Export the selected owner's sessions and their associated records as an MPX Parquet archive.
    /// The output directory must already exist.
    ///
    /// # Errors
    /// Returns an error for an invalid or missing session, or if the archive cannot be written.
    pub async fn export_sessions_parquet(
        &self,
        output: impl AsRef<Path>,
        owner: &str,
        sessions: &[&str],
    ) -> Result<()> {
        key_part(owner)?;
        if sessions.is_empty() {
            return Err(Error::Invalid("no sessions selected"));
        }
        for session in sessions {
            key_part(session)?;
        }
        self.export_parquet_snapshot(
            output.as_ref().to_path_buf(),
            Some(Selection {
                owner: owner.to_owned(),
                sessions: serde_json::to_string(sessions)?,
            }),
        )
        .await
    }

    async fn export_parquet_snapshot(
        &self,
        output: PathBuf,
        selection: Option<Selection>,
    ) -> Result<()> {
        run(&self.readers, move |db| {
            let tx = db.transaction()?;
            let selection = selection.as_ref();
            if let Some(selection) = selection {
                let missing: bool = tx.query_row(
                    "SELECT EXISTS (SELECT value FROM json_each(?2) EXCEPT
                       SELECT conversation FROM conversations WHERE owner = ?1 AND started IS NOT NULL)",
                    [&selection.owner, &selection.sessions],
                    |row| row.get(0),
                )?;
                if missing {
                    return Err(Error::Invalid("one or more trace sessions do not exist"));
                }
            }
            let mut archive = ArchiveWriter::new(output)?;
            export_requests(&tx, &mut archive, selection)?;
            export_sessions(&tx, &mut archive, selection)?;
            export_transcripts(&tx, &mut archive, selection)?;
            tx.commit()?;
            archive.finish()
        })
        .await
    }
}

fn scope_filter(selection: Option<&Selection>, column: &str) -> String {
    selection.map_or_else(String::new, |_| {
        format!(" AND {column} IN ({SELECTED_SCOPES})")
    })
}

fn parameters(selection: Option<&Selection>) -> impl rusqlite::Params {
    params_from_iter(
        selection
            .into_iter()
            .flat_map(|filter| [&filter.owner, &filter.sessions]),
    )
}

fn key(row: &Row<'_>) -> rusqlite::Result<ConversationKey> {
    Ok(ConversationKey {
        owner: row.get(0)?,
        conversation: row.get(1)?,
    })
}

fn export_sessions(
    db: &Connection,
    archive: &mut ArchiveWriter,
    selection: Option<&Selection>,
) -> Result<()> {
    let filter = scope_filter(selection, "c.scope");
    let mut statement = db.prepare(&format!(
        "SELECT c.owner, c.conversation,
                (SELECT max(r.started) FROM requests r WHERE r.scope = c.scope)
         FROM conversations c WHERE c.started IS NOT NULL{filter}
         ORDER BY c.owner, c.conversation",
    ))?;
    let mut rows = statement.query(parameters(selection))?;
    while let Some(row) = rows.next()? {
        archive.write_session(&key(row)?, row.get::<_, Option<i64>>(2)?.map(time))?;
    }
    Ok(())
}

fn export_requests(
    db: &Connection,
    archive: &mut ArchiveWriter,
    selection: Option<&Selection>,
) -> Result<()> {
    let filter = scope_filter(selection, "r.scope");
    let mut requests = db.prepare(&format!(
        "SELECT r.key, json(r.payload) FROM requests r
         WHERE 1{filter} ORDER BY r.scope, r.started, r.id",
    ))?;
    let mut rows = requests.query(parameters(selection))?;
    while let Some(row) = rows.next()? {
        let key = row.get_ref(0)?.as_blob().map_err(rusqlite::Error::from)?;
        let payload = row.get_ref(1)?.as_str().map_err(rusqlite::Error::from)?;
        let (request, attempts) = read_logs(db, key, payload, true)?;
        archive.write_request(request, attempts)?;
    }
    Ok(())
}

fn transcript_frame<'a>(row: &'a Row<'_>, column: usize) -> Result<&'a [u8]> {
    Ok(row
        .get_ref(column)?
        .as_blob()
        .map_err(rusqlite::Error::from)?)
}

fn export_transcripts(
    db: &Connection,
    archive: &mut ArchiveWriter,
    selection: Option<&Selection>,
) -> Result<()> {
    let filter = scope_filter(selection, "a.scope");
    let mut calls = db.prepare(&format!(
        "SELECT c.owner, c.conversation, a.payload, a.bytes
         FROM calls a JOIN conversations c ON c.scope = a.scope
         WHERE 1{filter} ORDER BY a.scope, a.id",
    ))?;
    let mut rows = calls.query(parameters(selection))?;
    let mut decoder = TranscriptDecoder::default();
    while let Some(row) = rows.next()? {
        let call: ExportCall<'_> = serde_json::from_slice(
            decoder.payload(transcript_frame(row, 2)?, read_size(row, 3)?)?,
        )?;
        // Keep fields written by earlier versions, including fields the current model ignores.
        archive.write_call_fields(
            &key(row)?,
            &call.header,
            call.envelope.user_agent.as_deref(),
            call.envelope.request.get().as_bytes().to_vec(),
            &call.envelope.outcome,
            call.envelope.tokens.as_ref(),
        )?;
    }

    let mut messages = db.prepare(&format!(
        "WITH RECURSIVE reachable(scope, id) AS (
             SELECT a.scope, a.tip FROM calls a WHERE a.tip IS NOT NULL{filter}
             UNION
             SELECT n.scope, n.parent FROM reachable r JOIN nodes n USING (scope, id)
             WHERE n.parent IS NOT NULL
         )
         SELECT c.owner, c.conversation, r.id, n.parent, n.payload, n.bytes
         FROM reachable r JOIN conversations c ON c.scope = r.scope
         LEFT JOIN nodes n ON n.scope = r.scope AND n.id = r.id",
    ))?;
    let mut rows = messages.query(parameters(selection))?;
    while let Some(row) = rows.next()? {
        let node = MessageNode {
            id: row.get(2)?,
            parent: row.get(3)?,
            message: decoder.decode(transcript_frame(row, 4)?, read_size(row, 5)?)?,
        };
        archive.write_message(&key(row)?, &node)?;
    }
    Ok(())
}
