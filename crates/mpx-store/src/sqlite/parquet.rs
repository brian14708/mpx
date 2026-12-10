use std::path::{Path, PathBuf};

use futures_util::TryStreamExt as _;
use mpx_graph::snapshot::CallPath;
use sqlx::{
    Connection as _, QueryBuilder, Row as _, Sqlite as Database,
    sqlite::{SqliteConnection as Connection, SqliteRow},
};

use super::{READ_BATCH_SIZE, Sqlite, graph::TranscriptDecoder, read_logs, read_size, time};
use crate::{ConversationKey, Error, Result, key_part, parquet::ArchiveWriter};

struct Selection {
    owner: String,
    sessions: String,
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
        let store = self.clone();
        let runtime = tokio::runtime::Handle::current();
        tokio::task::spawn_blocking(move || runtime.block_on(async move {
            let mut db = store.reader().await?;
            let mut tx = db.begin().await?;
            let selection = selection.as_ref();
            if let Some(selection) = selection {
                let missing = sqlx::query_scalar!(
                    r#"SELECT EXISTS (SELECT value FROM json_each(?2) EXCEPT
                           SELECT conversation FROM conversations WHERE owner = ?1 AND started IS NOT NULL)
                       AS "missing!: bool""#,
                    selection.owner, selection.sessions,
                ).fetch_one(&mut *tx).await?;
                if missing {
                    return Err(Error::Invalid("one or more trace sessions do not exist"));
                }
            }
            let mut archive = ArchiveWriter::new(output)?;
            export_requests(&mut tx, &mut archive, selection).await?;
            export_sessions(&mut tx, &mut archive, selection).await?;
            export_transcripts(&mut tx, &mut archive, selection).await?;
            tx.commit().await?;
            drop(db);
            archive.finish()
        })).await.map_err(|error| Error::Backend(Box::new(error)))?
    }
}

fn filter_scope(query: &mut QueryBuilder<Database>, selection: Option<&Selection>, column: &str) {
    if let Some(selection) = selection {
        query
            .push(format!(
                " AND {column} IN (SELECT scope FROM conversations WHERE owner = "
            ))
            .push_bind(&selection.owner)
            .push(" AND conversation IN (SELECT value FROM json_each(")
            .push_bind(&selection.sessions)
            .push(")))");
    }
}

fn key(row: &SqliteRow) -> sqlx::Result<ConversationKey> {
    Ok(ConversationKey {
        owner: row.try_get(0)?,
        conversation: row.try_get(1)?,
    })
}

async fn export_sessions(
    db: &mut Connection,
    archive: &mut ArchiveWriter,
    selection: Option<&Selection>,
) -> Result<()> {
    let mut query = QueryBuilder::new(
        "SELECT c.owner, c.conversation,
                (SELECT max(r.started) FROM requests r WHERE r.scope = c.scope)
         FROM conversations c WHERE c.started IS NOT NULL",
    );
    filter_scope(&mut query, selection, "c.scope");
    query.push(" ORDER BY c.owner, c.conversation");
    let mut rows = query.build().fetch(db);
    while let Some(row) = rows.try_next().await? {
        archive.write_session(&key(&row)?, row.try_get::<Option<i64>, _>(2)?.map(time))?;
    }
    Ok(())
}

struct RequestCursor {
    scope: Option<Vec<u8>>,
    started: i64,
    id: String,
    key: Vec<u8>,
}

async fn export_requests(
    db: &mut Connection,
    archive: &mut ArchiveWriter,
    selection: Option<&Selection>,
) -> Result<()> {
    let mut cursor = None::<RequestCursor>;
    loop {
        let mut query =
            QueryBuilder::new("SELECT r.scope, r.started, r.id, r.key FROM requests r WHERE 1");
        filter_scope(&mut query, selection, "r.scope");
        if let Some(cursor) = &cursor {
            // NULL scopes sort first, but SQLite row comparisons with NULL are unknown.
            if let Some(scope) = &cursor.scope {
                query
                    .push(" AND (r.scope, r.started, r.id, r.key) > (")
                    .push_bind(scope)
                    .push(", ");
            } else {
                query.push(" AND (r.scope IS NOT NULL OR (r.scope IS NULL AND (r.started, r.id, r.key) > (");
            }
            query
                .push_bind(cursor.started)
                .push(", ")
                .push_bind(&cursor.id)
                .push(", ")
                .push_bind(&cursor.key)
                .push(")");
            if cursor.scope.is_none() {
                query.push("))");
            }
        }
        query
            .push(" ORDER BY r.scope, r.started, r.id, r.key LIMIT ")
            .push_bind(READ_BATCH_SIZE);
        let rows = query.build().fetch_all(&mut *db).await?;
        let more = rows.len() == usize::from(READ_BATCH_SIZE);
        for row in rows {
            let row = RequestCursor {
                scope: row.try_get(0)?,
                started: row.try_get(1)?,
                id: row.try_get(2)?,
                key: row.try_get(3)?,
            };
            let payload = sqlx::query_scalar!(
                r#"SELECT json(payload) AS "payload!: String" FROM requests WHERE key = ?"#,
                row.key,
            )
            .fetch_one(&mut *db)
            .await?;
            let (request, attempts) = read_logs(db, &row.key, &payload, true).await?;
            archive.write_request(request, attempts)?;
            cursor = Some(row);
        }
        if !more {
            break;
        }
    }
    Ok(())
}

fn transcript_frame(row: &SqliteRow, column: usize) -> Result<&[u8]> {
    row.try_get::<Option<&[u8]>, _>(column)?
        .ok_or(Error::Invalid("missing transcript frame"))
}

async fn export_transcripts(
    db: &mut Connection,
    archive: &mut ArchiveWriter,
    selection: Option<&Selection>,
) -> Result<()> {
    let mut query = QueryBuilder::new(
        "SELECT c.owner, c.conversation, a.payload, a.bytes
         FROM calls a JOIN conversations c ON c.scope = a.scope WHERE 1",
    );
    filter_scope(&mut query, selection, "a.scope");
    query.push(" ORDER BY a.scope, a.id");
    let mut decoder = TranscriptDecoder::default();
    {
        let mut rows = query.build().fetch(&mut *db);
        while let Some(row) = rows.try_next().await? {
            let call: CallPath = decoder.decode(transcript_frame(&row, 2)?, read_size(&row, 3)?)?;
            archive.write_call(
                &key(&row)?,
                &call.envelope,
                call.tip.as_deref(),
                call.length,
            )?;
        }
    }

    let mut query = QueryBuilder::new(
        "WITH RECURSIVE reachable(scope, id) AS (
             SELECT a.scope, a.tip FROM calls a WHERE a.tip IS NOT NULL",
    );
    filter_scope(&mut query, selection, "a.scope");
    query.push(
        " UNION
             SELECT n.scope, n.parent FROM reachable r JOIN nodes n USING (scope, id)
             WHERE n.parent IS NOT NULL
         )
         SELECT c.owner, c.conversation, r.id, n.parent, n.payload, n.bytes
         FROM reachable r JOIN conversations c ON c.scope = r.scope
         LEFT JOIN nodes n ON n.scope = r.scope AND n.id = r.id",
    );
    let mut rows = query.build().fetch(db);
    while let Some(row) = rows.try_next().await? {
        let id: &str = row.try_get(2)?;
        let parent: Option<&str> = row.try_get(3)?;
        let message = decoder.decode(transcript_frame(&row, 4)?, read_size(&row, 5)?)?;
        archive.write_message(&key(&row)?, id, parent, &message)?;
    }
    Ok(())
}
