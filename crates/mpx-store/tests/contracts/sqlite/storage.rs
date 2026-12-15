//! SQLite storage layout, compression, deduplication, GC, compaction, and schema version contracts.

use mpx_graph::{ThreadMetadata, ThreadRole};
use mpx_protocol::{ContentBlock, EnumToken, Extensions, Message, Protocol, Role};
use mpx_store::{ConversationKey, Error, RequestQuery, Sqlite, StoreBackend};
use sqlx::AssertSqlSafe;

use super::{bundle, inspect, key, transcript_tool};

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
    let nodes: i64 = sqlx::query_scalar("SELECT count(*) FROM messages")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(nodes, 3);
    assert_eq!(db.storage_stats().await?.pending_messages, 1);
    assert_eq!(db.conversations("owner", None, 10).await?, []);
    assert!(
        db.conversation(&scope)
            .await?
            .transcript
            .nodes()
            .next()
            .is_none()
    );

    let reopened = Sqlite::open(&path).await?;
    let revived = bundle(&scope, "new", 2, vec![message; 2]);
    reopened.ingest(vec![revived.clone()]).await?;
    reopened.checkpoint().await?;
    assert_eq!(reopened.storage_stats().await?.pending_messages, 0);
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
    assert_eq!(snapshot.transcript.nodes().count(), 64);
    assert_eq!(
        snapshot.transcript.call("64").unwrap().request.messages,
        history
    );
    assert_eq!(db.call(&scope, "64").await?, snapshot.transcript.call("64"));
    assert_eq!(db.storage_stats().await?.pending_messages, 0);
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
            SELECT metadata AS value FROM requests
            UNION ALL SELECT usage FROM requests
            UNION ALL SELECT metadata FROM attempts
        )",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(valid_jsonb, 3);
    let rows: Vec<(Vec<u8>, i64)> =
        sqlx::query_as("SELECT data, original_size FROM blobs WHERE compression='zstd'")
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
    reopened.verify().await?;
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
    let parts: i64 = sqlx::query_scalar("SELECT count(DISTINCT tools_blob_id) FROM calls")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(parts, 2);
    let roots: i64 = sqlx::query_scalar("SELECT count(*) FROM messages WHERE parent_id IS NULL")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(roots, 3);
    let count:i64=sqlx::query_scalar("SELECT count(*) FROM calls WHERE json_type(metadata,'$.request.messages') IS NULL AND json_type(metadata,'$.request.tools') IS NULL AND tools_blob_id IS NOT NULL").fetch_one(&mut inspector).await?;
    assert_eq!(count, 4);
    let conversation = db.conversation(&scope).await?;
    db.restore(conversation.clone()).await?;
    assert_eq!(db.conversation(&scope).await?, conversation);

    assert_eq!(db.prune(&scope.owner, 3, 100).await?, 2);
    assert_eq!(db.call(&scope, "third").await?, records[2].call);
    assert_eq!(db.prune(&scope.owner, 4, 100).await?, 1);
    let remaining: i64 = sqlx::query_scalar("SELECT count(DISTINCT tools_blob_id) FROM calls")
        .fetch_one(&mut inspector)
        .await?;
    assert_eq!(remaining, 1);
    assert_eq!(db.call(&other_scope, "separate").await?, records[3].call);
    assert_eq!(db.delete_conversation(&other_scope).await?, 1);
    let remaining: i64 = sqlx::query_scalar("SELECT count(DISTINCT tools_blob_id) FROM calls")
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

#[tokio::test]
async fn runtime_events_restore_delete_and_replay() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("runtime");
    let mut record = bundle(&scope, "c", 1, vec![Message::text(Role::User, "hi")]);
    record.request.event.provider = Some("example".into());
    let event = mpx_graph::Event::builder()
        .id("e")
        .timestamp_ns(100)
        .duration_ns(7)
        .name("inference")
        .signal(mpx_graph::Signal::Interval)
        .attributes(std::collections::BTreeMap::from([(
            "mpx.call_id".into(),
            serde_json::json!("c"),
        )]))
        .build();
    let mut note = mpx_graph::Event::annotation(
        "note",
        110,
        mpx_graph::Locator::Call { call: "c".into() },
        mpx_graph::Fact::TurnMembership("turn".into()),
    )?;
    note.attributes
        .insert("score".into(), serde_json::json!(0.9));
    let events = [event, note];
    db.append_events(&scope, &events).await?;
    assert_eq!(db.events(&scope).await?, events);
    db.ingest(vec![record]).await?;
    let first = db.conversation(&scope).await?;
    assert_eq!(
        first.transcript.call_metrics()["c"].provider.as_deref(),
        Some("example")
    );
    assert_eq!(first.transcript.annotation_stats().matched, 2);
    db.delete_conversation(&scope).await?;
    assert_eq!(db.events(&scope).await?, []);
    db.restore(first.clone()).await?;
    let restored = db.conversation(&scope).await?;
    assert_eq!(first, restored);
    assert_eq!(
        restored
            .transcript
            .thread("c")
            .unwrap()
            .steps()
            .last()
            .unwrap()
            .end_time_ns,
        Some(107)
    );
    Ok(())
}

#[tokio::test]
#[ignore = "manual storage and resolution benchmark"]
async fn runtime_overhead() -> mpx_store::Result<()> {
    use std::time::Instant;
    for count in [100_u64, 1000, 10_000] {
        let tmp = tempfile::tempdir()?;
        let db = Sqlite::open(tmp.path().join("benchmark.db")).await?;
        let scope = key("benchmark");
        let events: Vec<_> = (0..count)
            .map(|i| {
                mpx_graph::Event::builder()
                    .id(format!("event-{i:026}"))
                    .timestamp_ns(1_800_000_000_000_000_000 + i)
                    .duration_ns(12_345_678)
                    .source("antigravity")
                    .name("antigravity.gen_ai.usage")
                    .signal(mpx_graph::Signal::Interval)
                    .attributes(std::collections::BTreeMap::from([
                        ("response_id".into(), serde_json::json!(format!("resp-{i}"))),
                        (
                            "antigravity.execution_id".into(),
                            serde_json::json!(format!("turn-{i}")),
                        ),
                    ]))
                    .build()
            })
            .collect();
        let mut call_sequences = 0..count;
        for chunk in events.chunks(128) {
            db.ingest(
                chunk
                    .iter()
                    .zip(&mut call_sequences)
                    .map(|(e, sequence)| {
                        bundle(
                            &scope,
                            &sequence.to_string(),
                            sequence,
                            vec![Message::text(Role::User, e.id.clone())],
                        )
                    })
                    .collect(),
            )
            .await?;
        }
        db.compact().await?;
        let baseline = db.storage_stats().await?.database_bytes;
        let start = Instant::now();
        for batch in events.chunks(128) {
            db.append_events(&scope, batch).await?;
        }
        let ingest = start.elapsed();
        let wal = db.storage_stats().await?.wal_bytes;
        db.compact().await?;
        let added = db.storage_stats().await?.database_bytes - baseline;
        let start = Instant::now();
        let capture = db.conversation(&scope).await?;
        let load = start.elapsed();
        let start = Instant::now();
        assert_eq!(capture.transcript.annotation_stats().matched, events.len());
        let resolve = start.elapsed();
        let start = Instant::now();
        for i in 0..count {
            std::hint::black_box(capture.transcript.thread(&i.to_string()).unwrap().steps());
        }
        eprintln!(
            "{count} calls, {} bytes/call, WAL {wal}, write {ingest:?}, read {load:?}, resolve {resolve:?}, project {:?}",
            added / count,
            start.elapsed()
        );
    }
    Ok(())
}

#[tokio::test]
async fn runtime_conflict_rolls_back_across_statement_boundaries() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("rollback");
    let mut events: Vec<_> = (0..129)
        .map(|i| {
            mpx_graph::Event::builder()
                .id(format!("id-{i}"))
                .timestamp_ns(i)
                .name("tool.result")
                .signal(mpx_graph::Signal::Instant)
                .build()
        })
        .collect();
    events.push(events[128].clone());
    events[129].timestamp_ns += 1;
    assert!(matches!(
        db.append_events(&scope, &events).await,
        Err(Error::Conflict(_))
    ));
    assert_eq!(db.events(&scope).await?, []);
    events[129].timestamp_ns -= 1;
    db.append_events(&scope, &events).await?;
    assert_eq!(db.events(&scope).await?, events[..129]);
    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn backup_preserves_history_evidence_and_separate_blob_pins() -> mpx_store::Result<()> {
    use mpx_store::{AnnotationRecord, AnnotationTarget, OtlpArchive, RawBody, RawExchange};
    let tmp = tempfile::tempdir()?;
    let db = Sqlite::open(tmp.path().join("live.db")).await?;
    let scope = key("owner");
    let bytes = b"repeat me".repeat(4096);
    let mut b = bundle(&scope, "one", 1, vec![Message::text(Role::User, "hello")]);
    let c = b.call.as_mut().unwrap();
    c.request.tools = vec![transcript_tool()];
    c.links.trace = Some(mpx_store::TraceContext {
        trace_id: [1; 16],
        span_id: Some([2; 8]),
        parent_span_id: Some([3; 8]),
        flags: 1,
    });
    b.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: bytes.clone(),
            complete: true,
        }),
        response: None,
    });
    b.attempts[0].raw = b.request.raw.clone();
    db.ingest(vec![b.clone()]).await?;
    let first = db
        .put_blob("owner", &bytes, "text/plain", Some("a"))
        .await?;
    let second = db
        .put_blob("owner", &bytes, "application/octet-stream", Some("b"))
        .await?;
    assert_eq!(first.digest, second.digest);
    assert_ne!(first.filename, second.filename);
    let digest = first.digest.as_deref().unwrap();
    assert!(!db.has_blob("other", digest).await?);
    assert!(db.get_blob("other", digest).await?.is_none());
    assert!(db.release_blob("owner", digest).await?);
    assert!(!db.has_blob("owner", digest).await?);
    let stats = db.storage_stats().await?;
    assert_eq!(stats.blob_reference_count, 5);
    assert_eq!(stats.blob_count, 4);
    assert!(stats.blob_original_bytes < stats.blob_referenced_bytes);
    let archive = OtlpArchive {
        id: "archive".into(),
        agent: "codex".into(),
        signal: "logs".into(),
        payload: vec![],
    };
    let event = mpx_graph::Event::builder()
        .id("archive")
        .timestamp_ns(100)
        .source("codex")
        .signal(mpx_graph::Signal::Instant)
        .build();
    db.append_telemetry(
        &scope,
        std::slice::from_ref(&event),
        std::slice::from_ref(&archive),
    )
    .await?;
    let annotation = AnnotationRecord {
        target: AnnotationTarget::Session,
        target_id: scope.conversation.clone(),
        namespace: "mpx.eval".into(),
        updated_at: 100,
        data: serde_json::Map::new(),
    };
    db.put_annotation(&scope, &annotation).await?;
    let snapshot = tmp.path().join("snapshot.db");
    db.backup_to(&snapshot).await?;
    assert!(db.backup_to(&snapshot).await.is_err());
    assert_eq!(db.prune("owner", 2, 1).await?, 1);
    db.checkpoint().await?;
    assert_eq!(db.events(&scope).await?, vec![event.clone()]);
    assert_eq!(db.otlp_archives(&scope).await?, vec![archive.clone()]);
    assert_eq!(db.annotations(&scope, None, None).await?, vec![annotation]);
    db.delete_conversation(&scope).await?;
    db.checkpoint().await?;
    assert_eq!(db.storage_stats().await?.blob_count, 0);
    let reopened = Sqlite::open_read_only(&snapshot).await?;
    reopened.verify().await?;
    assert_eq!(
        reopened.bundles("owner", RequestQuery::default()).await?,
        vec![b]
    );
    assert_eq!(reopened.events(&scope).await?, vec![event]);
    assert_eq!(reopened.otlp_archives(&scope).await?, vec![archive]);
    let mut inspector = inspect(&snapshot).await?;
    let tables: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(tables, 8);
    sqlx::query("UPDATE requests SET has_warnings=1-has_warnings")
        .execute(&mut inspector)
        .await?;
    assert!(reopened.verify().await.is_err());
    sqlx::query("UPDATE requests SET has_warnings=1-has_warnings")
        .execute(&mut inspector)
        .await?;
    reopened.verify().await?;
    sqlx::query("UPDATE blobs SET data=zeroblob(length(data)) WHERE compression='zstd'")
        .execute(&mut inspector)
        .await?;
    assert!(reopened.verify().await.is_err());
    let rejected = tmp.path().join("corrupt.db");
    assert!(reopened.backup_to(&rejected).await.is_err());
    assert!(!rejected.exists());
    Ok(())
}

#[tokio::test]
async fn archive_conflict_rolls_back_events_and_new_blobs() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let mut a = mpx_store::OtlpArchive {
        id: "one".into(),
        agent: "codex".into(),
        signal: "traces".into(),
        payload: vec![1],
    };
    db.append_telemetry(&scope, &[], std::slice::from_ref(&a))
        .await?;
    a.payload.push(2);
    let event = mpx_graph::Event::builder()
        .id("evt")
        .timestamp_ns(1)
        .build();
    assert!(matches!(
        db.append_telemetry(&scope, &[event], &[a]).await,
        Err(Error::Conflict(_))
    ));
    assert_eq!(db.events(&scope).await?, vec![]);
    assert_eq!(db.storage_stats().await?.blob_count, 1);
    Ok(())
}

#[tokio::test]
async fn reject_unsigned_timestamp_overflow() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let mut b = bundle(&key("owner"), "big", 1, vec![]);
    b.request.event.observed_at = u64::MAX;
    assert!(matches!(db.ingest(vec![b]).await, Err(Error::Invalid(_))));
    Ok(())
}

#[tokio::test]
async fn snapshot_sweeps_only_the_copy_and_keeps_pins() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let source = tmp.path().join("live.db");
    let target = tmp.path().join("snapshot ?#%.db");
    let db = Sqlite::open(&source).await?;
    for owner in ["keep", "release"] {
        let upload = db.put_blob(owner, b"shared", "text/plain", None).await?;
        if owner == "release" {
            db.release_blob(owner, upload.digest.as_deref().unwrap())
                .await?;
        }
    }
    let scope = key("keep");
    db.ingest(vec![bundle(
        &scope,
        "old",
        1,
        vec![Message::text(Role::User, "old"); 1027],
    )])
    .await?;
    db.prune("keep", 2, 1).await?;
    let before = db.storage_stats().await?;
    assert_eq!(before.pending_messages, 1);
    assert!(before.pending_blobs > 0);
    assert!(Sqlite::open_immutable(&source).await.is_err());
    Sqlite::open_read_only(&source)
        .await?
        .backup_to(&target)
        .await?;
    let copy = Sqlite::open_immutable(&target).await?;
    assert!(copy.change_reader().await.is_err());
    assert!(copy.checkpoint().await.is_err());
    let stats = copy.storage_stats().await?;
    assert_eq!(stats.pending_messages, 0);
    assert_eq!(stats.pending_blobs, 0);
    assert_eq!(stats.pinned_blobs, 1);
    assert_eq!(stats.blob_count, 1);
    assert_eq!(stats.free_bytes, 0);
    assert_eq!(
        db.storage_stats().await?.pending_blobs,
        before.pending_blobs
    );
    assert_eq!(db.storage_stats().await?.pending_messages, 1);
    db.checkpoint().await?;
    assert_eq!(db.storage_stats().await?.blob_count, 1);
    Ok(())
}

#[tokio::test]
async fn modern_schema_and_diagnostics() -> mpx_store::Result<()> {
    use mpx_protocol::{Diagnostic, DiagnosticKind, DiagnosticStage};
    let tmp = tempfile::tempdir()?;
    let file = tmp.path().join("trace.db");
    let db = Sqlite::open(&file).await?;
    let mut record = bundle(&key("local"), "example", 1, vec![]);
    record.request.diagnostics.push(
        Diagnostic::builder()
            .stage(DiagnosticStage::ClientRequestDecode)
            .kind(DiagnosticKind::Dropped)
            .protocol(Protocol::ChatCompletions)
            .path("$.input")
            .message("test")
            .build(),
    );
    db.ingest(vec![record]).await?;
    assert_eq!(db.diagnostic_counts().await?["dropped"], 1);
    if let Some(objects) = db.object_sizes().await? {
        assert!(objects.iter().any(|o| o.name == "requests" && o.bytes > 0));
        assert!(objects.iter().all(|o| o.unused_bytes <= o.bytes));
    }
    let mut inspector = inspect(&file).await?;
    let flags: (i64, i64, i64) = sqlx::query_as(
        "SELECT (SELECT wr FROM pragma_table_list WHERE name='annotations'),
                (SELECT hidden FROM pragma_table_xinfo('attempts') WHERE name='cost'),
                (SELECT count(*) FROM pragma_table_info('blobs') WHERE name='gc_pending')",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(flags, (1, 2, 0));
    Ok(())
}
