use std::collections::HashSet;

use futures_util::TryStreamExt as _;
use mpx_graph::{
    CallRecord, MessageGraph,
    snapshot::{CallPath, MessageNode, Snapshot},
};
use mpx_protocol::Message;
use sqlx::{Connection as _, sqlite::SqliteConnection as Connection};
use zstd::DEFAULT_COMPRESSION_LEVEL;

use super::{decoded_size, digest_key, ordered, sql_size};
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
    let payload = serde_json::to_vec(call)?;
    let frame = zstd::bulk::compress(&payload, DEFAULT_COMPRESSION_LEVEL)?;
    let id = &call.envelope.id;
    let bytes = sql_size(payload.len());
    let inserted = sqlx::query!(
        "INSERT INTO calls (scope, id, tip, payload, bytes)
         VALUES (?, ?, ?, ?, ?)
         ON CONFLICT (scope, id) DO NOTHING",
        scope,
        id,
        call.tip,
        frame,
        bytes,
    )
    .execute(&mut *db)
    .await?;
    if inserted.rows_affected() != 0 {
        return Ok(());
    }

    let row = sqlx::query!(
        r#"SELECT bytes AS "bytes!: i64", payload FROM calls WHERE scope = ? AND id = ?"#,
        scope,
        id,
    )
    .fetch_optional(db)
    .await?
    .ok_or_else(|| Error::Conflict(id.clone()))?;
    let size = decoded_size(row.bytes)?;
    if size != payload.len() || row.payload != frame {
        let mut decoder = TranscriptDecoder::default();
        let stored = decoder.payload(&row.payload, size)?;
        // Earlier captures include IR defaults that compact serialization omits.
        if stored != payload
            && serde_json::to_vec(&serde_json::from_slice::<CallPath>(stored)?)? != payload
        {
            return Err(Error::Conflict(id.clone()));
        }
    }
    Ok(())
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
        let payload = serde_json::to_vec(message)?;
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
    pub(super) fn payload(&mut self, frame: &[u8], bytes: usize) -> Result<&[u8]> {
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

    pub(super) fn decode<T: serde::de::DeserializeOwned>(
        &mut self,
        frame: &[u8],
        bytes: usize,
    ) -> Result<T> {
        Ok(serde_json::from_slice(self.payload(frame, bytes)?)?)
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

struct StoredCall {
    bytes: i64,
    payload: Vec<u8>,
    id: String,
    tip: Option<String>,
}

pub(super) async fn read_conversation(
    db: &mut Connection,
    key: ConversationKey,
) -> Result<Conversation> {
    let scope = digest_key(&key)?;
    let mut calls = Vec::new();
    let mut decoder = TranscriptDecoder::default();
    {
        let mut rows = sqlx::query_as!(
            StoredCall,
            r#"SELECT bytes AS "bytes!: i64", payload, id, tip FROM calls WHERE scope = ?"#,
            scope,
        )
        .fetch(&mut *db);
        while let Some(row) = rows.try_next().await? {
            calls.push(read_call(&row, &mut decoder)?);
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
            message: decoder.decode(&frame, decoded_size(bytes)?)?,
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
    let Some(row) = sqlx::query_as!(
        StoredCall,
        r#"SELECT bytes AS "bytes!: i64", payload, id, tip FROM calls WHERE scope = ? AND id = ?"#,
        scope,
        id,
    )
    .fetch_optional(&mut *db)
    .await?
    else {
        return Ok(None);
    };
    let mut decoder = TranscriptDecoder::default();
    let mut call = read_call(&row, &mut decoder)?;
    if !call.envelope.request.messages.is_empty() {
        return Err(Error::Invalid("call envelope mismatch"));
    }
    call.envelope.request.messages =
        read_path(db, &scope, call.tip, call.length, &mut decoder).await?;
    Ok(Some(call.envelope))
}

fn read_call(row: &StoredCall, decoder: &mut TranscriptDecoder) -> Result<CallPath> {
    let call: CallPath = decoder.decode(&row.payload, decoded_size(row.bytes)?)?;
    if row.id != call.envelope.id || row.tip != call.tip {
        return Err(Error::Invalid("call key or tip mismatch"));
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
        messages.push(decoder.decode(&row.payload, decoded_size(row.bytes)?)?);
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
