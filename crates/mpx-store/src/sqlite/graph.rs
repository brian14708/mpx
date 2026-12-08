use std::collections::HashSet;

use mpx_graph::{
    CallRecord, MessageGraph,
    snapshot::{CallPath, MessageNode, Snapshot},
};
use mpx_protocol::Message;
use rusqlite::{Connection, OptionalExtension, Row, TransactionBehavior, params, types::ValueRef};
use zstd::DEFAULT_COMPRESSION_LEVEL;

use super::{digest_key, ordered, read_size, sql_size};
use crate::{Conversation, ConversationKey, Error, Result};

const GC_BATCH_SIZE: usize = 1024;

pub(super) fn update_scope(
    db: &Connection,
    scope: &[u8],
    key: &ConversationKey,
    started: u64,
) -> Result<()> {
    db.prepare_cached(
        "INSERT INTO conversations (scope, owner, conversation, started)
         VALUES (?, ?, ?, ?)
         ON CONFLICT (scope) DO UPDATE SET started = excluded.started
         WHERE conversations.started IS NULL OR excluded.started > conversations.started",
    )?
    .execute(params![
        scope,
        key.owner,
        key.conversation,
        ordered(started)
    ])?;
    Ok(())
}

pub(super) fn write_transcript(db: &Connection, scope: &[u8], snapshot: &Snapshot) -> Result<()> {
    for node in snapshot.nodes() {
        write_node(db, scope, &node.id, node.parent.as_deref(), &node.message)?;
    }
    for call in snapshot.calls() {
        write_call(db, scope, call)?;
    }
    Ok(())
}

fn write_call(db: &Connection, scope: &[u8], call: &CallPath) -> Result<()> {
    let payload = serde_json::to_vec(call)?;
    let frame = zstd::bulk::compress(&payload, DEFAULT_COMPRESSION_LEVEL)?;
    let id = &call.envelope.id;
    let bytes = sql_size(payload.len());
    let inserted = db
        .prepare_cached(
            "INSERT INTO calls (scope, id, tip, payload, bytes)
             VALUES (?, ?, ?, ?, ?)
             ON CONFLICT (scope, id) DO NOTHING",
        )?
        .execute(params![scope, id, call.tip, frame, bytes])?;
    if inserted != 0 {
        return Ok(());
    }

    let mut statement =
        db.prepare_cached("SELECT bytes, payload FROM calls WHERE scope = ? AND id = ?")?;
    let mut rows = statement.query(params![scope, id])?;
    let Some(row) = rows.next()? else {
        return Err(Error::Conflict(id.clone()));
    };
    let size = read_size(row, 0)?;
    let existing = row.get_ref(1)?.as_blob().map_err(rusqlite::Error::from)?;
    if size != payload.len() || existing != frame {
        let mut decoder = TranscriptDecoder::default();
        let stored = decoder.payload(existing, size)?;
        // Earlier captures include IR defaults that compact serialization omits.
        if stored != payload
            && serde_json::to_vec(&serde_json::from_slice::<CallPath>(stored)?)? != payload
        {
            return Err(Error::Conflict(id.clone()));
        }
    }
    Ok(())
}

fn write_node(
    db: &Connection,
    scope: &[u8],
    id: &str,
    parent: Option<&str>,
    message: &Message,
) -> Result<()> {
    // Node ids digest the parent and message, so an existing id already holds this content.
    let exists = db
        .prepare_cached("SELECT 1 FROM nodes WHERE scope = ? AND id = ?")?
        .exists(params![scope, id])?;
    if !exists {
        let payload = serde_json::to_vec(message)?;
        db.prepare_cached(
            "INSERT INTO nodes (scope, id, parent, payload, bytes) VALUES (?, ?, ?, ?, ?)",
        )?
        .execute(params![
            scope,
            id,
            parent,
            zstd::bulk::compress(&payload, DEFAULT_COMPRESSION_LEVEL)?,
            sql_size(payload.len())
        ])?;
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

pub(super) fn restore(db: &mut Connection, conversation: &Conversation) -> Result<()> {
    conversation.validate()?;
    let scope = digest_key(&conversation.key)?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let snapshot = conversation.transcript.snapshot();
    if snapshot.calls().len() != 0 {
        update_scope(&tx, &scope, &conversation.key, 0)?;
    }
    write_transcript(&tx, &scope, snapshot)?;
    tx.commit()?;
    Ok(())
}

pub(super) fn read_conversation(db: &Connection, key: ConversationKey) -> Result<Conversation> {
    let scope = digest_key(&key)?;
    let mut calls = Vec::new();
    let mut statement =
        db.prepare_cached("SELECT bytes, payload, id, tip FROM calls WHERE scope = ?")?;
    let mut rows = statement.query([&scope])?;
    let mut decoder = TranscriptDecoder::default();
    while let Some(row) = rows.next()? {
        calls.push(read_call(row, &mut decoder)?);
    }
    let nodes = read_conversation_nodes(db, &scope, &mut decoder)?;
    let transcript = MessageGraph::from_snapshot(Snapshot::new(&key.conversation, nodes, calls)?);
    Ok(Conversation { key, transcript })
}

fn read_conversation_nodes(
    db: &Connection,
    scope: &[u8],
    decoder: &mut TranscriptDecoder,
) -> Result<Vec<MessageNode>> {
    let mut nodes = Vec::new();
    // UNION visits each shared ancestor once. Starting at call tips skips nodes awaiting GC.
    let mut statement = db.prepare_cached(
        "WITH RECURSIVE reachable(id) AS (
             SELECT tip FROM calls WHERE scope = ?1 AND tip IS NOT NULL
             UNION
             SELECT n.parent FROM reachable r JOIN nodes n ON n.scope = ?1 AND n.id = r.id
             WHERE n.parent IS NOT NULL
         )
         SELECT r.id, n.parent, n.bytes, n.payload
         FROM reachable r LEFT JOIN nodes n ON n.scope = ?1 AND n.id = r.id",
    )?;
    let mut rows = statement.query([scope])?;
    while let Some(row) = rows.next()? {
        if row.get_ref(2)? == ValueRef::Null {
            return Err(Error::Invalid("missing message node"));
        }
        let bytes = read_size(row, 2)?;
        let frame = row.get_ref(3)?.as_blob().map_err(rusqlite::Error::from)?;
        nodes.push(MessageNode {
            id: row.get(0)?,
            parent: row.get(1)?,
            message: decoder.decode(frame, bytes)?,
        });
    }
    Ok(nodes)
}

pub(super) fn exact_call(
    db: &Connection,
    key: &ConversationKey,
    id: &str,
) -> Result<Option<CallRecord>> {
    let scope = digest_key(key)?;
    let mut statement =
        db.prepare_cached("SELECT bytes, payload, id, tip FROM calls WHERE scope = ? AND id = ?")?;
    let mut rows = statement.query(params![scope, id])?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let mut decoder = TranscriptDecoder::default();
    let mut call = read_call(row, &mut decoder)?;
    if !call.envelope.request.messages.is_empty() {
        return Err(Error::Invalid("call envelope mismatch"));
    }
    call.envelope.request.messages = read_path(db, &scope, call.tip, call.length, &mut decoder)?;
    Ok(Some(call.envelope))
}

fn read_call(row: &Row<'_>, decoder: &mut TranscriptDecoder) -> Result<CallPath> {
    let bytes = read_size(row, 0)?;
    let frame = row.get_ref(1)?.as_blob().map_err(rusqlite::Error::from)?;
    let call: CallPath = decoder.decode(frame, bytes)?;
    if row.get_ref(2)?.as_str().map_err(rusqlite::Error::from)? != call.envelope.id
        || row.get::<_, Option<String>>(3)? != call.tip
    {
        return Err(Error::Invalid("call key or tip mismatch"));
    }
    Ok(call)
}

fn read_path(
    db: &Connection,
    scope: &[u8],
    mut next: Option<String>,
    length: usize,
    decoder: &mut TranscriptDecoder,
) -> Result<Vec<Message>> {
    let mut messages = Vec::new();
    let mut statement =
        db.prepare_cached("SELECT parent, bytes, payload FROM nodes WHERE scope = ? AND id = ?")?;
    let mut seen = HashSet::new();
    while let Some(id) = next.take() {
        if messages.len() == length || seen.contains(&id) {
            return Err(Error::Invalid("message path length or cycle"));
        }
        let mut rows = statement.query(params![scope, id])?;
        let row = rows.next()?.ok_or(Error::Invalid("missing message node"))?;
        seen.insert(id);
        next = row.get(0)?;
        let bytes = read_size(row, 1)?;
        let frame = row.get_ref(2)?.as_blob().map_err(rusqlite::Error::from)?;
        messages.push(decoder.decode(frame, bytes)?);
    }
    if messages.len() != length {
        return Err(Error::Invalid("message path length"));
    }
    messages.reverse();
    Ok(messages)
}

pub(super) fn prune(db: &mut Connection, owner: &str, before: u64, limit: i64) -> Result<usize> {
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute_batch(
        "CREATE TEMP TABLE IF NOT EXISTS prune_batch(key BLOB, scope BLOB, id TEXT, has_call INTEGER);",
    )?;
    let deleted = tx.execute(
        "INSERT INTO prune_batch (key, scope, id, has_call)
         SELECT key, scope, id, has_call FROM requests
         WHERE owner = ? AND started < ? ORDER BY started, id LIMIT ?",
        params![owner, ordered(before), limit],
    )?;
    // Keep an inactive scope as the foreign-key parent until its node queue drains.
    tx.execute_batch(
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
    )?;
    collect(&tx)?;
    tx.commit()?;
    Ok(deleted)
}

pub(super) fn collect(db: &Connection) -> Result<bool> {
    let mut candidate = db.prepare_cached("SELECT scope, id FROM gc LIMIT 1")?;
    let mut remove_candidate = db.prepare_cached("DELETE FROM gc WHERE scope = ? AND id = ?")?;
    let mut remove_node = db.prepare_cached(
        "DELETE FROM nodes WHERE scope = ?1 AND id = ?2
           AND NOT EXISTS (SELECT 1 FROM calls WHERE scope = ?1 AND tip = ?2)
           AND NOT EXISTS (SELECT 1 FROM nodes WHERE scope = ?1 AND parent = ?2)
         RETURNING parent",
    )?;
    let mut enqueue = db.prepare_cached("INSERT OR IGNORE INTO gc (scope, id) VALUES (?, ?)")?;
    let mut remove_inactive_scope = db.prepare_cached(
        "DELETE FROM conversations WHERE scope = ?1 AND started IS NULL
           AND NOT EXISTS (SELECT 1 FROM nodes WHERE scope = ?1)
           AND NOT EXISTS (SELECT 1 FROM gc WHERE scope = ?1)",
    )?;
    for _ in 0..GC_BATCH_SIZE {
        let next: Option<(Vec<u8>, String)> = candidate
            .query_row([], |row| Ok((row.get(0)?, row.get(1)?)))
            .optional()?;
        let Some((scope, id)) = next else {
            return Ok(false);
        };
        remove_candidate.execute(params![scope, id])?;
        let parent: Option<String> = remove_node
            .query_row(params![scope, id], |row| row.get(0))
            .optional()?
            .flatten();
        if let Some(parent) = parent {
            enqueue.execute(params![scope, parent])?;
        } else {
            remove_inactive_scope.execute([scope])?;
        }
    }
    Ok(true)
}
