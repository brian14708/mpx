use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params, types::ValueRef};
use zstd::DEFAULT_COMPRESSION_LEVEL;

use super::{digest_key, ordered, read_size, sql_size};
use crate::{
    CallHeader, CallRecord, CompactCall, Conversation, ConversationKey, Error, MessageNode,
    ReadLimits, Result,
    graph::{ResolvedBranch, branch_headers},
};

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

pub(super) fn write_call(db: &Connection, scope: &[u8], call: &CompactCall) -> Result<()> {
    let payload = serde_json::to_vec(call)?;
    let frame = zstd::bulk::compress(&payload, DEFAULT_COMPRESSION_LEVEL)?;
    let id = &call.header.id;
    let header = serde_json::to_string(&call.header)?;
    let bytes = sql_size(payload.len());
    let inserted = db
        .prepare_cached(
            "INSERT INTO calls (scope, id, tip, payload, header, bytes, header_bytes)
             VALUES (?, ?, ?, ?, jsonb(?), ?, ?)
             ON CONFLICT (scope, id) DO NOTHING",
        )?
        .execute(params![
            scope,
            id,
            call.header.tip,
            frame,
            header,
            bytes,
            sql_size(header.len())
        ])?;
    if inserted != 0 {
        return Ok(());
    }

    let mut statement =
        db.prepare_cached("SELECT payload FROM calls WHERE scope = ? AND id = ? AND bytes = ?")?;
    let mut rows = statement.query(params![scope, id, bytes])?;
    if let Some(row) = rows.next()? {
        let existing = row.get_ref(0)?.as_blob().map_err(rusqlite::Error::from)?;
        if existing == frame
            || TranscriptDecoder::default().payload(existing, payload.len())? == payload
        {
            return Ok(());
        }
    }
    Err(Error::Conflict(id.to_owned()))
}

pub(super) fn write_node(db: &Connection, scope: &[u8], node: &MessageNode) -> Result<()> {
    // Node ids digest the parent and message, so an existing id already holds this content.
    let exists = db
        .prepare_cached("SELECT 1 FROM nodes WHERE scope = ? AND id = ?")?
        .exists(params![scope, node.id])?;
    if !exists {
        let payload = serde_json::to_vec(&node.message)?;
        db.prepare_cached(
            "INSERT INTO nodes (scope, id, parent, payload, bytes) VALUES (?, ?, ?, ?, ?)",
        )?
        .execute(params![
            scope,
            node.id,
            node.parent,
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

pub(super) fn restore(
    db: &mut Connection,
    conversation: &Conversation,
    limits: ReadLimits,
) -> Result<()> {
    conversation.validate(limits)?;
    let scope = digest_key(&conversation.key)?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if !conversation.calls.is_empty() {
        update_scope(&tx, &scope, &conversation.key, 0)?;
    }
    for node in conversation.nodes.values() {
        write_node(&tx, &scope, node)?;
    }
    for call in conversation.calls.values() {
        write_call(&tx, &scope, call)?;
    }
    tx.commit()?;
    Ok(())
}

pub(super) fn read_conversation(
    db: &Connection,
    key: ConversationKey,
    mut limits: ReadLimits,
) -> Result<Conversation> {
    let scope = digest_key(&key)?;
    let mut snapshot = Conversation::new(key);
    let mut statement = db.prepare_cached(
        "SELECT bytes, CASE WHEN bytes <= ? THEN payload END FROM calls WHERE scope = ?",
    )?;
    let mut rows = statement.query(params![sql_size(limits.bytes), scope])?;
    let mut decoder = TranscriptDecoder::default();
    while let Some(row) = rows.next()? {
        let bytes = read_size(row, 0)?;
        spend(&mut limits, bytes)?;
        let frame = row.get_ref(1)?.as_blob().map_err(rusqlite::Error::from)?;
        let call: CompactCall = decoder.decode(frame, bytes)?;
        snapshot.calls.insert(call.header.id.clone(), call);
    }
    read_conversation_nodes(db, &scope, &mut snapshot, limits)?;
    Ok(snapshot)
}

pub(super) fn read_messages(
    db: &Connection,
    key: ConversationKey,
    mut limits: ReadLimits,
) -> Result<(
    Vec<CallHeader>,
    std::collections::BTreeMap<String, MessageNode>,
)> {
    let scope = digest_key(&key)?;
    let tx = db.unchecked_transaction()?;
    let headers = read_headers(&tx, &scope, &mut limits)?;
    limits.rows -= headers.len();
    let mut snapshot = Conversation::new(key);
    read_conversation_nodes(&tx, &scope, &mut snapshot, limits)?;
    tx.commit()?;
    Ok((headers, snapshot.nodes))
}

fn read_conversation_nodes(
    db: &Connection,
    scope: &[u8],
    snapshot: &mut Conversation,
    mut limits: ReadLimits,
) -> Result<()> {
    // UNION visits each shared ancestor once. Starting at call tips skips nodes awaiting GC.
    let mut statement = db.prepare_cached(
        "WITH RECURSIVE reachable(id) AS (
             SELECT tip FROM calls WHERE scope = ?1 AND tip IS NOT NULL
             UNION
             SELECT n.parent FROM reachable r JOIN nodes n ON n.scope = ?1 AND n.id = r.id
             WHERE n.parent IS NOT NULL
         )
         SELECT r.id, n.parent, n.bytes, CASE WHEN n.bytes <= ?2 THEN n.payload END
         FROM reachable r LEFT JOIN nodes n ON n.scope = ?1 AND n.id = r.id",
    )?;
    let mut rows = statement.query(params![scope, sql_size(limits.bytes)])?;
    let mut decoder = TranscriptDecoder::default();
    while let Some(row) = rows.next()? {
        check_limits(1, 0, limits)?;
        if row.get_ref(2)? == ValueRef::Null {
            return Err(Error::Invalid("missing message node"));
        }
        let bytes = read_size(row, 2)?;
        spend(&mut limits, bytes)?;
        let frame = row.get_ref(3)?.as_blob().map_err(rusqlite::Error::from)?;
        let id: String = row.get(0)?;
        snapshot.nodes.insert(
            id.clone(),
            MessageNode {
                id,
                parent: row.get(1)?,
                message: decoder.decode(frame, bytes)?,
            },
        );
    }
    Ok(())
}

pub(super) fn read_branch(
    db: &Connection,
    key: ConversationKey,
    id: &str,
    mut limits: ReadLimits,
) -> Result<Conversation> {
    let scope = digest_key(&key)?;
    let headers = read_headers(db, &scope, &mut limits)?;
    let (branch, external) = branch_headers(&headers.iter().collect::<Vec<_>>(), id)?;
    let mut snapshot = Conversation::new(key);
    for header in &branch {
        let call = read_call(db, &scope, &header.id, &mut limits)?
            .ok_or(Error::Invalid("missing branch call"))?;
        read_path(db, &scope, header, &mut snapshot, &mut limits)?;
        snapshot.calls.insert(call.header.id.clone(), call);
    }
    snapshot.resolved_branch = Some(ResolvedBranch {
        selected_call: id.to_owned(),
        call_ids: branch.into_iter().map(|header| header.id.clone()).collect(),
        external_parent: external.map(str::to_owned),
    });
    Ok(snapshot)
}

fn read_headers(db: &Connection, scope: &[u8], limits: &mut ReadLimits) -> Result<Vec<CallHeader>> {
    let (rows, bytes) = db.query_row(
        "SELECT count(*), coalesce(sum(header_bytes), 0) FROM calls WHERE scope = ?",
        [scope],
        |row| Ok((read_size(row, 0)?, read_size(row, 1)?)),
    )?;
    check_limits(rows, bytes, *limits)?;
    limits.bytes -= bytes;
    let mut statement =
        db.prepare_cached("SELECT json(header) FROM calls WHERE scope = ? ORDER BY id")?;
    let mut rows = statement.query([scope])?;
    let mut headers = Vec::<CallHeader>::new();
    while let Some(row) = rows.next()? {
        headers.push(serde_json::from_str(&row.get::<_, String>(0)?)?);
    }
    Ok(headers)
}

pub(super) fn exact_call(
    db: &Connection,
    key: &ConversationKey,
    id: &str,
    mut limits: ReadLimits,
) -> Result<Option<CallRecord>> {
    let scope = digest_key(key)?;
    let Some(call) = read_call(db, &scope, id, &mut limits)? else {
        return Ok(None);
    };
    check_limits(call.header.length, 0, limits)?;
    let mut snapshot = Conversation::new(key.clone());
    read_path(db, &scope, &call.header, &mut snapshot, &mut limits)?;
    snapshot.calls.insert(call.header.id.clone(), call);
    snapshot.call(id)
}

fn read_call(
    db: &Connection,
    scope: &[u8],
    id: &str,
    limits: &mut ReadLimits,
) -> Result<Option<CompactCall>> {
    let mut statement = db.prepare_cached(
        "SELECT bytes, CASE WHEN bytes <= ? THEN payload END
         FROM calls WHERE scope = ? AND id = ?",
    )?;
    let mut rows = statement.query(params![sql_size(limits.bytes), scope, id])?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let bytes = read_size(row, 0)?;
    let frame = row
        .get_ref(1)?
        .as_blob_or_null()
        .map_err(rusqlite::Error::from)?
        .ok_or(Error::Limit("conversation bytes"))?;
    spend(limits, bytes)?;
    TranscriptDecoder::default().decode(frame, bytes).map(Some)
}

fn read_path(
    db: &Connection,
    scope: &[u8],
    header: &CallHeader,
    snapshot: &mut Conversation,
    limits: &mut ReadLimits,
) -> Result<()> {
    let mut next = header.tip.clone();
    if next.is_none() {
        return Ok(());
    }
    let mut statement = db.prepare_cached(
        "SELECT parent, bytes, CASE WHEN bytes <= ? THEN payload END
         FROM nodes WHERE scope = ? AND id = ?",
    )?;
    let mut decoder = TranscriptDecoder::default();
    while let Some(id) = next.take() {
        if snapshot.nodes.contains_key(&id) {
            break;
        }
        check_limits(1, 0, *limits)?;
        let mut rows = statement.query(params![sql_size(limits.bytes), scope, id])?;
        let row = rows.next()?.ok_or(Error::Invalid("missing message node"))?;
        let parent = row.get(0)?;
        let bytes = read_size(row, 1)?;
        let frame = row
            .get_ref(2)?
            .as_blob_or_null()
            .map_err(rusqlite::Error::from)?
            .ok_or(Error::Limit("conversation bytes"))?;
        spend(limits, bytes)?;
        next.clone_from(&parent);
        snapshot.nodes.insert(
            id.clone(),
            MessageNode {
                id,
                parent,
                message: decoder.decode(frame, bytes)?,
            },
        );
    }
    Ok(())
}

const fn check_limits(rows: usize, bytes: usize, limits: ReadLimits) -> Result<()> {
    if rows > limits.rows || bytes > limits.bytes {
        return Err(Error::Limit("conversation read"));
    }
    Ok(())
}

fn spend(limits: &mut ReadLimits, bytes: usize) -> Result<()> {
    check_limits(1, bytes, *limits)?;
    limits.rows -= 1;
    limits.bytes -= bytes;
    Ok(())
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
