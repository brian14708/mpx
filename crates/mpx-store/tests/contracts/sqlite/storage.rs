//! SQLite storage layout, compression, deduplication, GC, compaction, and schema version contracts.

use mpx_graph::{CallOutcome, ThreadMetadata, ThreadRole};
use mpx_protocol::{
    ContentBlock, EnumToken, Extensions, Message, Protocol, Role, TokenAlternative, TokenLogprob,
};
use mpx_store::{ConversationKey, Error, RequestQuery, Sqlite, StoreBackend};
use sqlx::AssertSqlSafe;

use super::{bundle, inspect, key, read_zstd_json, transcript_tool};

#[tokio::test]
async fn compact_truncates_the_wal_after_vacuum() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let db = Sqlite::open(tmp.path().join("compact.sqlite3")).await?;
    let scope = key("owner");
    db.ingest(vec![bundle(
        &scope,
        "large",
        1,
        vec![Message::text(Role::User, "x".repeat(64 * 1024))],
    )])
    .await?;
    db.compact().await?;
    assert_eq!(db.storage_stats().await?.wal_bytes, 0);
    Ok(())
}

#[tokio::test]
async fn pruning_a_large_graph_defers_cleanup_and_allows_revival() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path).await?;
    let scope = key("owner");
    let message = Message::text(Role::User, "message");
    db.ingest(vec![bundle(&scope, "old", 1, vec![message.clone(); 1027])])
        .await?;
    assert_eq!(db.prune("owner", 2, 1).await?, 1);
    let mut inspector = inspect(&path).await?;
    let nodes: i64 = sqlx::query_scalar("SELECT count(*) FROM nodes")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(nodes, 3);
    assert_eq!(db.storage_stats().await?.pending_nodes, 1);
    assert_eq!(db.conversations("owner", None, 10).await?, []);
    assert!(
        db.conversation(&scope)
            .await?
            .transcript
            .snapshot()
            .nodes()
            .next()
            .is_none()
    );

    let reopened = Sqlite::open(&path).await?;
    let revived = bundle(&scope, "new", 2, vec![message; 2]);
    reopened.ingest(vec![revived.clone()]).await?;
    reopened.checkpoint().await?;
    assert_eq!(reopened.storage_stats().await?.pending_nodes, 0);
    assert_eq!(reopened.conversations("owner", None, 10).await?.len(), 1);
    assert_eq!(reopened.call(&scope, "new").await?, revived.call);
    assert_eq!(reopened.prune("owner", 3, 1).await?, 1);
    let scopes: i64 = sqlx::query_scalar("SELECT count(*) FROM conversations")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(scopes, 0);
    Ok(())
}

#[tokio::test]
async fn common_prefix_storage_grows_with_distinct_nodes() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let mut history = Vec::new();
    let mut records = Vec::new();
    for turn in 1..=64 {
        history.push(Message::text(Role::User, format!("step {turn}")));
        records.push(bundle(&scope, &turn.to_string(), turn, history.clone()));
    }
    db.ingest(records).await?;
    let snapshot = db.conversation(&scope).await?;
    assert_eq!(snapshot.transcript.snapshot().nodes().count(), 64);
    assert_eq!(
        snapshot
            .transcript
            .snapshot()
            .call("64")
            .unwrap()
            .request
            .messages,
        history
    );
    assert_eq!(
        db.call(&scope, "64").await?,
        snapshot.transcript.snapshot().call("64")
    );
    assert_eq!(db.storage_stats().await?.pending_nodes, 0);
    Ok(())
}

#[tokio::test]
async fn sqlite_stores_jsonb_metadata_and_zstd_transcripts() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("jsonb.sqlite3");
    let scope = key("jsonb");
    let mut record = bundle(
        &scope,
        "first",
        1,
        vec![Message::text(Role::User, "hello ".repeat(1024))],
    );
    record.call.as_mut().unwrap().thread = Some(ThreadMetadata {
        role: ThreadRole::User {
            matches_session: true,
        },
        ..ThreadMetadata::new("codex:chat")
    });
    let db = Sqlite::open(&path).await?;
    db.ingest(vec![record.clone()]).await?;

    let mut inspector = inspect(&path).await?;
    let version: i32 = sqlx::query_scalar("PRAGMA user_version")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(version, mpx_store::SCHEMA_VERSION);
    let valid_jsonb: i64 = sqlx::query_scalar(
        "SELECT sum(json_valid(value, 8)) FROM (
            SELECT payload AS value FROM requests
            UNION ALL SELECT cache_writes FROM requests
            UNION ALL SELECT payload FROM attempts
        )",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(valid_jsonb, 3);
    let rows: Vec<(Vec<u8>, i64)> = sqlx::query_as(
        "SELECT payload, bytes FROM calls UNION ALL SELECT payload, bytes FROM nodes",
    )
    .fetch_all(&mut inspector)
    .await?;
    for (frame, bytes) in rows {
        let bytes = usize::try_from(bytes).unwrap();
        let payload = zstd::bulk::decompress(&frame, bytes)?;
        assert_eq!(payload.len(), bytes);
        assert!(serde_json::from_slice::<serde_json::Value>(&payload)?.is_object());
        assert!(frame.len() < bytes);
    }

    let reopened = Sqlite::open(&path).await?;
    let snapshot = reopened.conversation(&scope).await?;
    let read_only = Sqlite::open_read_only(&path).await?;
    assert_eq!(read_only.conversation(&scope).await?, snapshot);
    let (frame, bytes): (Vec<u8>, i64) = sqlx::query_as("SELECT payload, bytes FROM calls")
        .fetch_one(&mut inspector)
        .await?;
    let payload = zstd::bulk::decompress(&frame, usize::try_from(bytes).unwrap())?;
    let mut compressor = zstd::bulk::Compressor::new(1)?;
    compressor.include_checksum(true)?;
    let reencoded = compressor.compress(&payload)?;
    assert_ne!(frame, reencoded);
    sqlx::query("UPDATE calls SET payload = ?")
        .bind(&reencoded)
        .execute(&mut inspector)
        .await?;
    reopened.restore(snapshot.clone()).await?;

    let mut legacy: serde_json::Value = serde_json::from_slice(&payload)?;
    legacy["envelope"]["request"]["messages"] = serde_json::json!([]);
    legacy["envelope"]["request"]["extra"] = serde_json::Value::Null;
    let legacy = serde_json::to_vec(&legacy)?;
    sqlx::query("UPDATE calls SET payload = ?, bytes = ?")
        .bind(compressor.compress(&legacy)?)
        .bind(i64::try_from(legacy.len()).unwrap())
        .execute(&mut inspector)
        .await?;
    assert_eq!(reopened.conversation(&scope).await?, snapshot);
    reopened.restore(snapshot).await?;
    assert_eq!(
        reopened
            .bundles(&scope.owner, RequestQuery::default())
            .await?,
        vec![record],
    );
    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn sqlite_shares_instruction_prefixes_and_tool_catalogs() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("compact.sqlite3");
    let db = Sqlite::open(&path).await?;
    let scope = key("owner");
    let messages = vec![
        Message::text(Role::User, "hello"),
        Message::builder()
            .role(EnumToken::with_text(Role::System, "developer"))
            .protocol(Protocol::ChatCompletions)
            .content(vec![ContentBlock::Text {
                text: "keep".into(),
                extensions: Extensions::new().with_wire_field(
                    Protocol::ChatCompletions,
                    "vendor",
                    true,
                ),
            }])
            .build(),
    ];
    let make = |scope: &ConversationKey, id, sequence, instruction| {
        let mut input = messages.clone();
        input.insert(0, Message::text(Role::System, instruction));
        let mut bundle = bundle(scope, id, sequence, input);
        let call = bundle.call.as_mut().unwrap();
        call.request.tools = vec![transcript_tool()];
        let CallOutcome::Complete { response, .. } = &mut call.outcome else {
            unreachable!();
        };
        response.logprobs.insert(
            0,
            vec![
                TokenLogprob::builder().token("o").logprob(-0.25).build(),
                TokenLogprob::builder()
                    .token("k")
                    .logprob(-0.5)
                    .bytes(vec![])
                    .top_logprobs(vec![
                        TokenAlternative::builder().token("c").logprob(-1.0).build(),
                    ])
                    .build(),
            ],
        );
        bundle
    };
    let other_scope = key("other");
    let records = vec![
        make(&scope, "first", 1, "same instructions"),
        make(&scope, "second", 2, "same instructions"),
        make(&scope, "third", 3, "changed instructions"),
        make(&other_scope, "separate", 1, "same instructions"),
    ];
    db.ingest(records.clone()).await?;
    for record in &records {
        let scope = record.request.conversation.as_ref().unwrap();
        assert_eq!(
            db.call(scope, &record.request.request_id).await?,
            record.call
        );
    }
    let mut inspector = inspect(&path).await?;
    let parts: i64 = sqlx::query_scalar("SELECT count(*) FROM request_parts")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(parts, 2);
    let roots: i64 = sqlx::query_scalar("SELECT count(*) FROM nodes WHERE parent IS NULL")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(roots, 3);
    let call = read_zstd_json(
        &mut inspector,
        "SELECT payload, bytes FROM calls WHERE id = 'first'",
    )
    .await?;
    let request = &call["envelope"]["request"];
    assert!(request.get("messages").is_none());
    assert!(request.get("tools").is_none());
    let tokens = &call["envelope"]["outcome"]["response"]["logprobs"]["0"];
    assert_eq!(
        tokens,
        &serde_json::json!([
            {"token":"o", "logprob":-0.25},
            {"token":"k", "logprob":-0.5, "bytes":[], "top_logprobs":[{"token":"c", "logprob":-1.0}]}
        ])
    );

    let node = read_zstd_json(
        &mut inspector,
        "SELECT payload, bytes FROM nodes WHERE parent IS NULL AND scope = (
             SELECT scope FROM calls WHERE id = 'separate'
         )",
    )
    .await?;
    assert_eq!(
        node,
        serde_json::json!({"v":1, "role":"system", "content":["same instructions"]})
    );
    let conversation = db.conversation(&scope).await?;
    db.restore(conversation.clone()).await?;
    assert_eq!(db.conversation(&scope).await?, conversation);

    assert_eq!(db.prune(&scope.owner, 3, 100).await?, 2);
    assert_eq!(db.call(&scope, "third").await?, records[2].call);
    assert_eq!(db.prune(&scope.owner, 4, 100).await?, 1);
    let remaining: i64 = sqlx::query_scalar("SELECT count(*) FROM request_parts")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(remaining, 1);
    assert_eq!(db.call(&other_scope, "separate").await?, records[3].call);
    assert_eq!(db.delete_conversation(&other_scope).await?, 1);
    let remaining: i64 = sqlx::query_scalar("SELECT count(*) FROM request_parts")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(remaining, 0);
    Ok(())
}

#[tokio::test]
async fn mismatched_sqlite_version_requires_a_fresh_file() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    drop(Sqlite::open(&path).await?);
    let mut inspector = inspect(&path).await?;
    for version in [
        0,
        2_026_120_702,
        mpx_store::SCHEMA_VERSION - 1,
        mpx_store::SCHEMA_VERSION + 1,
    ] {
        sqlx::query(AssertSqlSafe(format!("PRAGMA user_version = {version}")))
            .execute(&mut inspector)
            .await?;
        assert!(matches!(
            Sqlite::open(&path).await,
            Err(Error::Invalid(
                "SQLite schema version mismatch, open a fresh database"
            ))
        ));
        assert!(matches!(
            Sqlite::open_read_only(&path).await,
            Err(Error::Invalid(
                "SQLite schema version mismatch, open a fresh database"
            ))
        ));
        let actual: i32 = sqlx::query_scalar("PRAGMA user_version")
            .fetch_one(&mut inspector)
            .await?;
        assert_eq!(actual, version);
    }
    Ok(())
}
