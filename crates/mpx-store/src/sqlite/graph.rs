use std::collections::HashSet;

use futures_util::TryStreamExt as _;
use mpx_graph::{
    CallRecord, MessageGraph,
    snapshot::{CallPath, MessageNode, Snapshot},
};
use mpx_protocol::{Message, Tool};
use sha2::{Digest as _, Sha256};
use sqlx::{
    Connection as _, Row as _,
    sqlite::{SqliteConnection as Connection, SqliteRow},
};
use zstd::DEFAULT_COMPRESSION_LEVEL;

use super::{codec, decoded_size, digest_key, ordered, sql_size};
use crate::{Conversation, ConversationKey, Error, Result};

const GC_BATCH_SIZE: usize = 1024;

pub(super) async fn update_scope(
    db: &mut Connection,
    scope: &[u8],
    key: &ConversationKey,
    started: u64,
) -> Result<()> {
    sqlx::query!(
        "INSERT INTO conversations (scope, owner, conversation, started)
         VALUES (?, ?, ?, ?)
         ON CONFLICT (scope) DO UPDATE SET started = excluded.started
         WHERE conversations.started IS NULL OR excluded.started > conversations.started",
        scope,
        key.owner,
        key.conversation,
        ordered(started),
    )
    .execute(db)
    .await?;
    Ok(())
}

pub(super) async fn write_transcript(
    db: &mut Connection,
    scope: &[u8],
    snapshot: &Snapshot,
) -> Result<()> {
    for node in snapshot.nodes() {
        write_node(db, scope, &node.id, node.parent.as_deref(), &node.message).await?;
    }
    for call in snapshot.calls() {
        write_call(db, scope, call).await?;
    }
    Ok(())
}

async fn write_call(db: &mut Connection, scope: &[u8], call: &CallPath) -> Result<()> {
    let id = &call.envelope.id;
    if let Some(row) = call_row(db, scope, id).await? {
        let stored = decode_call(&row, &mut TranscriptDecoder::default())?;
        if serde_json::to_vec(&stored)? != serde_json::to_vec(call)? {
            return Err(Error::Conflict(id.clone()));
        }
        return Ok(());
    }

    let tools = write_tools(db, scope, &call.envelope.request.tools).await?;
    let payload = codec::encode_call(call)?;
    let frame = zstd::bulk::compress(&payload, DEFAULT_COMPRESSION_LEVEL)?;
    let bytes = sql_size(payload.len());
    sqlx::query!(
        "INSERT INTO calls (scope, id, tip, payload, bytes, tools_id)
         VALUES (?, ?, ?, ?, ?, ?)",
        scope,
        id,
        call.tip,
        frame,
        bytes,
        tools,
    )
    .execute(db)
    .await?;
    Ok(())
}

async fn write_tools(db: &mut Connection, scope: &[u8], tools: &[Tool]) -> Result<Option<i64>> {
    if tools.is_empty() {
        return Ok(None);
    }
    let payload = serde_json::to_vec(tools)?;
    let digest = Sha256::digest(&payload);
    let digest = digest.as_slice();
    if let Some(id) = sqlx::query_scalar!(
        r#"SELECT id AS "id!: i64" FROM request_parts WHERE scope = ? AND digest = ?"#,
        scope,
        digest,
    )
    .fetch_optional(&mut *db)
    .await?
    {
        return Ok(Some(id));
    }
    let bytes = sql_size(payload.len());
    let frame = zstd::bulk::compress(&payload, DEFAULT_COMPRESSION_LEVEL)?;
    let id = sqlx::query_scalar!(
        r#"INSERT INTO request_parts (scope, digest, payload, bytes)
           VALUES (?, ?, ?, ?) RETURNING id AS "id!: i64""#,
        scope,
        digest,
        frame,
        bytes,
    )
    .fetch_one(db)
    .await?;
    Ok(Some(id))
}

async fn write_node(
    db: &mut Connection,
    scope: &[u8],
    id: &str,
    parent: Option<&str>,
    message: &Message,
) -> Result<()> {
    // Node ids digest the parent and message, so an existing id already holds this content.
    let exists = sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM nodes WHERE scope = ? AND id = ?) AS "present!: bool""#,
        scope,
        id,
    )
    .fetch_one(&mut *db)
    .await?;
    if !exists {
        let payload = codec::encode_message(message)?;
        sqlx::query!(
            "INSERT INTO nodes (scope, id, parent, payload, bytes) VALUES (?, ?, ?, ?, ?)",
            scope,
            id,
            parent,
            zstd::bulk::compress(&payload, DEFAULT_COMPRESSION_LEVEL)?,
            sql_size(payload.len()),
        )
        .execute(db)
        .await?;
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct TranscriptDecoder {
    decoder: zstd::bulk::Decompressor<'static>,
    buffer: Vec<u8>,
}

impl TranscriptDecoder {
    fn payload(&mut self, frame: &[u8], bytes: usize) -> Result<&[u8]> {
        if zstd::decompressed_size(frame).and_then(|size| usize::try_from(size).ok()) != Some(bytes)
        {
            return Err(Error::Invalid("stored transcript payload size"));
        }
        self.buffer.clear();
        self.buffer.reserve(bytes);
        self.decoder.decompress_to_buffer(frame, &mut self.buffer)?;
        if self.buffer.len() != bytes {
            return Err(Error::Invalid("stored transcript payload size"));
        }
        Ok(&self.buffer)
    }

    fn decode<T: serde::de::DeserializeOwned>(&mut self, frame: &[u8], bytes: usize) -> Result<T> {
        Ok(serde_json::from_slice(self.payload(frame, bytes)?)?)
    }

    pub(super) fn message(&mut self, frame: &[u8], bytes: usize) -> Result<Message> {
        codec::decode_message(self.payload(frame, bytes)?)
    }
}

pub(super) async fn restore(db: &mut Connection, conversation: &Conversation) -> Result<()> {
    conversation.validate()?;
    let scope = digest_key(&conversation.key)?;
    let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
    let snapshot = conversation.transcript.snapshot();
    if snapshot.calls().len() != 0 {
        update_scope(&mut tx, &scope, &conversation.key, 0).await?;
    }
    write_transcript(&mut tx, &scope, snapshot).await?;
    tx.commit().await?;
    Ok(())
}

async fn call_row(db: &mut Connection, scope: &[u8], id: &str) -> Result<Option<SqliteRow>> {
    Ok(
        sqlx::query("SELECT * FROM transcript_calls WHERE scope = ? AND id = ?")
            .bind(scope)
            .bind(id)
            .fetch_optional(db)
            .await?,
    )
}

pub(super) async fn read_conversation(
    db: &mut Connection,
    key: ConversationKey,
) -> Result<Conversation> {
    let scope = digest_key(&key)?;
    let mut calls = Vec::new();
    let mut decoder = TranscriptDecoder::default();
    {
        let mut rows = sqlx::query("SELECT * FROM transcript_calls WHERE scope = ?")
            .bind(&scope)
            .fetch(&mut *db);
        while let Some(row) = rows.try_next().await? {
            calls.push(decode_call(&row, &mut decoder)?);
        }
    }
    let nodes = read_conversation_nodes(db, &scope, &mut decoder).await?;
    let transcript = MessageGraph::from_snapshot(Snapshot::new(&key.conversation, nodes, calls)?);
    Ok(Conversation { key, transcript })
}

async fn read_conversation_nodes(
    db: &mut Connection,
    scope: &[u8],
    decoder: &mut TranscriptDecoder,
) -> Result<Vec<MessageNode>> {
    let mut nodes = Vec::new();
    // UNION visits each shared ancestor once. Starting at call tips skips nodes awaiting GC.
    let mut rows = sqlx::query!(
        r#"WITH RECURSIVE reachable(id) AS (
             SELECT tip FROM calls WHERE scope = ?1 AND tip IS NOT NULL
             UNION
             SELECT n.parent FROM reachable r JOIN nodes n ON n.scope = ?1 AND n.id = r.id
             WHERE n.parent IS NOT NULL
         )
         SELECT r.id AS "id!: String", n.parent AS "parent?: String",
                n.bytes AS "bytes?: i64", n.payload AS "payload?: Vec<u8>"
         FROM reachable r LEFT JOIN nodes n ON n.scope = ?1 AND n.id = r.id"#,
        scope,
    )
    .fetch(db);
    while let Some(row) = rows.try_next().await? {
        let (Some(bytes), Some(frame)) = (row.bytes, row.payload) else {
            return Err(Error::Invalid("missing message node"));
        };
        nodes.push(MessageNode {
            id: row.id,
            parent: row.parent,
            message: decoder.message(&frame, decoded_size(bytes)?)?,
        });
    }
    Ok(nodes)
}

pub(super) async fn exact_call(
    db: &mut Connection,
    key: &ConversationKey,
    id: &str,
) -> Result<Option<CallRecord>> {
    let scope = digest_key(key)?;
    let Some(row) = call_row(db, &scope, id).await? else {
        return Ok(None);
    };
    let mut decoder = TranscriptDecoder::default();
    let mut call = decode_call(&row, &mut decoder)?;
    if !call.envelope.request.messages.is_empty() {
        return Err(Error::Invalid("call envelope mismatch"));
    }
    call.envelope.request.messages =
        read_path(db, &scope, call.tip, call.length, &mut decoder).await?;
    Ok(Some(call.envelope))
}

pub(super) fn decode_call(row: &SqliteRow, decoder: &mut TranscriptDecoder) -> Result<CallPath> {
    let frame: &[u8] = row.try_get("payload")?;
    let mut call: CallPath = decoder.decode(frame, decoded_size(row.try_get("bytes")?)?)?;
    let id: &str = row.try_get("id")?;
    let tip: Option<&str> = row.try_get("tip")?;
    if id != call.envelope.id || tip != call.tip.as_deref() {
        return Err(Error::Invalid("call key or tip mismatch"));
    }
    let request = &mut call.envelope.request;
    if row.try_get::<Option<i64>, _>("tools_id")?.is_some() {
        if !request.tools.is_empty() {
            return Err(Error::Invalid("duplicate call tools"));
        }
        let frame = row
            .try_get::<Option<&[u8]>, _>("tools_payload")?
            .ok_or(Error::Invalid("missing call tools"))?;
        let bytes = row
            .try_get::<Option<i64>, _>("tools_bytes")?
            .ok_or(Error::Invalid("missing call tools size"))?;
        request.tools = decoder.decode(frame, decoded_size(bytes)?)?;
    }
    Ok(call)
}

async fn read_path(
    db: &mut Connection,
    scope: &[u8],
    mut next: Option<String>,
    length: usize,
    decoder: &mut TranscriptDecoder,
) -> Result<Vec<Message>> {
    let mut messages = Vec::new();
    let mut seen = HashSet::new();
    while let Some(id) = next.take() {
        if messages.len() == length || seen.contains(&id) {
            return Err(Error::Invalid("message path length or cycle"));
        }
        let row = sqlx::query!(
            r#"SELECT parent, bytes AS "bytes!: i64", payload FROM nodes WHERE scope = ? AND id = ?"#,
            scope, id,
        ).fetch_optional(&mut *db).await?.ok_or(Error::Invalid("missing message node"))?;
        seen.insert(id);
        next = row.parent;
        messages.push(decoder.message(&row.payload, decoded_size(row.bytes)?)?);
    }
    if messages.len() != length {
        return Err(Error::Invalid("message path length"));
    }
    messages.reverse();
    Ok(messages)
}

pub(super) async fn prune(
    db: &mut Connection,
    owner: &str,
    before: u64,
    limit: i64,
) -> Result<usize> {
    let mut tx = db.begin_with("BEGIN IMMEDIATE").await?;
    sqlx::raw_sql(
        "CREATE TEMP TABLE IF NOT EXISTS prune_batch(key BLOB, scope BLOB, id TEXT, has_call INTEGER);",
    ).execute(&mut *tx).await?;
    // SQLx describes queries on a separate connection, where this TEMP table is absent.
    let deleted = sqlx::query(
        "INSERT INTO prune_batch (key, scope, id, has_call)
         SELECT key, scope, id, has_call FROM requests
         WHERE owner = ? AND started < ? ORDER BY started, id LIMIT ?",
    )
    .bind(owner)
    .bind(ordered(before))
    .bind(limit)
    .execute(&mut *tx)
    .await?;
    // Keep an inactive scope as the foreign-key parent until its node queue drains.
    sqlx::raw_sql(
        "INSERT OR IGNORE INTO gc (scope, id) SELECT c.scope, c.tip FROM calls c
             JOIN prune_batch p ON p.scope = c.scope AND p.id = c.id
             WHERE p.has_call AND c.tip IS NOT NULL;
         DELETE FROM calls WHERE (scope, id) IN (SELECT scope, id FROM prune_batch WHERE has_call);
         DELETE FROM requests WHERE key IN (SELECT key FROM prune_batch);
         UPDATE conversations SET started = coalesce(
             (SELECT max(r.started) FROM requests r WHERE r.scope = conversations.scope),
             CASE WHEN EXISTS (SELECT 1 FROM calls WHERE calls.scope = conversations.scope)
                  THEN -9223372036854775808 END)
             WHERE scope IN (SELECT scope FROM prune_batch);
         DELETE FROM conversations WHERE scope IN (SELECT scope FROM prune_batch)
             AND started IS NULL
             AND NOT EXISTS (SELECT 1 FROM nodes WHERE nodes.scope = conversations.scope)
             AND NOT EXISTS (SELECT 1 FROM gc WHERE gc.scope = conversations.scope);
         DELETE FROM prune_batch;",
    )
    .execute(&mut *tx)
    .await?;
    collect(&mut tx).await?;
    tx.commit().await?;
    usize::try_from(deleted.rows_affected()).map_err(|_| Error::Invalid("prune count out of range"))
}

pub(super) async fn collect(db: &mut Connection) -> Result<bool> {
    for _ in 0..GC_BATCH_SIZE {
        let Some(next) = sqlx::query!("SELECT scope, id FROM gc LIMIT 1")
            .fetch_optional(&mut *db)
            .await?
        else {
            return Ok(false);
        };
        let scope = next.scope;
        let id = next.id;
        sqlx::query!("DELETE FROM gc WHERE scope = ? AND id = ?", scope, id)
            .execute(&mut *db)
            .await?;
        let parent = sqlx::query_scalar!(
            "DELETE FROM nodes WHERE scope = ?1 AND id = ?2
               AND NOT EXISTS (SELECT 1 FROM calls WHERE scope = ?1 AND tip = ?2)
               AND NOT EXISTS (SELECT 1 FROM nodes WHERE scope = ?1 AND parent = ?2)
             RETURNING parent",
            scope,
            id,
        )
        .fetch_optional(&mut *db)
        .await?
        .flatten();
        if let Some(parent) = parent {
            sqlx::query!(
                "INSERT OR IGNORE INTO gc (scope, id) VALUES (?, ?)",
                scope,
                parent
            )
            .execute(&mut *db)
            .await?;
        } else {
            sqlx::query!(
                "DELETE FROM conversations WHERE scope = ?1 AND started IS NULL
                   AND NOT EXISTS (SELECT 1 FROM nodes WHERE scope = ?1)
                   AND NOT EXISTS (SELECT 1 FROM gc WHERE scope = ?1)",
                scope,
            )
            .execute(&mut *db)
            .await?;
        }
    }
    Ok(true)
}
