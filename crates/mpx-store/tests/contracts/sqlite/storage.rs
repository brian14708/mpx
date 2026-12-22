//! SQLite storage layout, compression, deduplication, GC, compaction, and schema version contracts.

use mpx_graph::{ThreadMetadata, ThreadRole};
use mpx_model::{Block, EnumToken, Extensions, Message, Protocol, Role};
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
async fn ingest_rejects_more_than_1024_bundles_without_writing() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let record = bundle(&scope, "repeated", 1, vec![Message::user("hello")]);
    db.ingest(vec![record.clone(); 1024]).await?;
    assert_eq!(
        db.requests("owner", RequestQuery::default()).await?.len(),
        1
    );

    let mut extra = bundle(&scope, "rejected", 2, vec![Message::user("hello")]);
    extra.request.event.model = Some("different".into());
    assert!(matches!(
        db.ingest(vec![extra; 1025]).await,
        Err(Error::Limit("ingest bundles"))
    ));
    assert!(db.request("owner", "rejected").await?.is_none());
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
async fn shared_replies_survive_multiple_read_batches() -> mpx_store::Result<()> {
    use mpx_graph::{CallRecord, MessageGraph};
    use mpx_model::{ModelRequest, ModelResponse};
    use mpx_store::Conversation;

    let db = Sqlite::memory().await?;
    let key = key("owner");
    let mut request = ModelRequest::new("model", [Message::user("hello")]);
    request.tools = [transcript_tool()].into();
    let calls = (0..257).map(|i| {
        let reply = ModelResponse::text(format!("reply {}", i % 3));
        CallRecord::new(i.to_string(), i, request.clone(), reply)
    });
    let original = Conversation {
        transcript: MessageGraph::from_calls(&key.conversation, calls)?,
        key,
    };
    db.restore(original.clone()).await?;
    let loaded = db.conversation(&original.key).await?;
    assert_eq!(original, loaded);
    // One input message, one catalog, and three distinct outcomes.
    assert_eq!(db.storage_stats().await?.blob_count, 5);
    let tools = |id: &str| {
        &loaded
            .transcript
            .call_path(id)
            .unwrap()
            .envelope
            .request
            .tools
    };
    assert!(std::ptr::eq(tools("0").as_slice(), tools("256").as_slice()));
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
            .content(vec![Block::Text(
                mpx_model::TextBlock::new("keep").with_extensions(
                    Extensions::new().with_wire_field(Protocol::ChatCompletions, "vendor", true),
                ),
            )])
            .build(),
    ];
    let make = |scope: &ConversationKey, id, sequence, instruction| {
        let mut input = messages.clone();
        input.insert(0, Message::text(Role::System, instruction));
        let mut bundle = bundle(scope, id, sequence, input);
        let call = bundle.call.as_mut().unwrap();
        call.request.tools = [transcript_tool()].into();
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
    let mut calls = conversation.transcript.calls();
    let mut first = calls.next().unwrap().request.tools;
    let second = calls.next().unwrap().request.tools;
    assert!(std::ptr::eq(first.as_slice(), second.as_slice()));
    first.clear();
    assert_eq!(second.as_slice(), [transcript_tool()]);
    assert_eq!(
        conversation.transcript.call("first").unwrap().request.tools,
        second
    );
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
async fn snapshot_measurements_survive_restore_and_conflicts_are_atomic() -> mpx_store::Result<()> {
    use mpx_graph::{CallMetrics, MessageGraph};
    use mpx_store::Conversation;
    let db = Sqlite::memory().await?;
    let scope = key("metrics");
    let call = bundle(&scope, "c", 1, vec![Message::user("hi")])
        .call
        .unwrap();
    let snapshot = |id: &str, cost| -> mpx_store::Result<Conversation> {
        let measured = CallMetrics::builder()
            .started_at_ns(1)
            .observed_at_ns(10)
            .time_to_first_token_ns(3)
            .duration_ns(9)
            .retry_count(2)
            .request_id("request")
            .provider("provider")
            .cost_usd(cost)
            .cost_source("estimated")
            .build();
        let transcript = MessageGraph::from_calls(&scope.conversation, [call.clone()])?
            .with_call_metrics([(id.to_owned(), measured)].into());
        Ok(Conversation {
            key: scope.clone(),
            transcript,
        })
    };
    let original = snapshot("c", 0.25)?;
    db.restore(original.clone()).await?;
    db.restore(original.clone()).await?;
    assert!(db.request(&scope.owner, "c").await?.is_none());
    assert!(matches!(
        db.restore(snapshot("c", 0.5)?).await,
        Err(Error::Conflict(_))
    ));
    assert!(matches!(
        db.restore(snapshot("unknown", 0.5)?).await,
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        db.restore(snapshot("c", f64::NAN)?).await,
        Err(Error::Invalid(_))
    ));
    let loaded = db.conversation(&scope).await?;
    assert_eq!(
        original.transcript.call_metrics(),
        loaded.transcript.call_metrics()
    );
    db.verify().await?;
    Ok(())
}

#[tokio::test]
async fn attached_log_supersedes_snapshot_measurements_without_dropping_other_fields()
-> mpx_store::Result<()> {
    use mpx_graph::{CallMetrics, MessageGraph};
    use mpx_store::Conversation;
    let db = Sqlite::memory().await?;
    let scope = key("logged");
    let mut record = bundle(&scope, "c", 7, vec![Message::user("hi")]);
    record.request.event.provider = Some("observed".into());
    let measurements = CallMetrics::builder()
        .started_at_ns(100)
        .provider("prior")
        .duration_ns(21)
        .retry_count(5)
        .cost_usd(0.25)
        .cost_source("reported")
        .build();
    let transcript = MessageGraph::from_calls(&scope.conversation, [record.call.clone().unwrap()])?
        .with_call_metrics([("c".to_owned(), measurements)].into());
    db.restore(Conversation {
        key: scope.clone(),
        transcript,
    })
    .await?;
    assert_eq!(
        db.session_summaries("logged", None, 1)
            .await?
            .first()
            .map(|s| s.started_at),
        Some(100)
    );
    db.ingest(vec![record]).await?;
    assert_eq!(
        db.session_summaries("logged", None, 1).await?[0].started_at,
        7
    );
    let current = db.conversation(&scope).await?;
    let effective = &current.transcript.call_metrics()["c"];
    assert_eq!(effective.provider.as_deref(), Some("observed"));
    assert_eq!(effective.duration_ns, Some(1));
    assert_eq!(effective.retry_count, Some(0));
    assert_eq!(effective.cost_usd, Some(0.25));
    assert_eq!(effective.cost_source.as_deref(), Some("reported"));
    db.restore(current.clone()).await?;
    let replayed = db.conversation(&scope).await?;
    assert_eq!(
        current.transcript.call_metrics(),
        replayed.transcript.call_metrics()
    );
    db.verify().await?;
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
        first.transcript.call_metrics(),
        restored.transcript.call_metrics()
    );
    // The measured gateway completion takes precedence over the interval
    // event's inferred end time (107), both before and after restoring.
    for snapshot in [first, restored] {
        assert_eq!(snapshot.transcript.events(), &events);
        assert_eq!(
            snapshot
                .transcript
                .thread("c")
                .unwrap()
                .steps()
                .last()
                .unwrap()
                .end_time_ns,
            Some(2)
        );
    }
    Ok(())
}

#[tokio::test]
#[ignore = "exercises the full 64 MiB event frame limit"]
async fn restore_regroups_large_runtime_events_by_encoded_size() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("runtime");
    // Individually accepted events can exceed a frame when restored together.
    for i in 0..65 {
        let event = mpx_graph::Event::builder()
            .id(format!("event-{i}"))
            .timestamp_ns(i)
            .name("x".repeat(1 << 20))
            .build();
        db.append_events(&scope, &[event]).await?;
    }
    let snapshot = db.conversation(&scope).await?;
    let restored = Sqlite::memory().await?;
    restored.restore(snapshot).await?;
    let events = restored.events(&scope).await?;
    assert_eq!(events.len(), 65);
    for (i, event) in events.iter().enumerate() {
        assert_eq!(event.id, format!("event-{i}"));
        assert_eq!(event.name.as_ref().unwrap().len(), 1 << 20);
    }
    restored.append_events(&scope, &events).await?;
    restored.verify().await
}

#[tokio::test]
async fn event_batches_preserve_standalone_json_depth() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let db = Sqlite::open(tmp.path().join("events.db")).await?;
    let scope = key("runtime");
    // The event and attributes objects leave room for 125 nested arrays.
    let json = format!(
        r#"{{"id":"deep","timestamp_ns":2,"attributes":{{"value":{}42{}}}}}"#,
        "[".repeat(125),
        "]".repeat(125)
    );
    let ordinary = mpx_graph::Event::builder()
        .id("ordinary")
        .timestamp_ns(1)
        .build();
    let events = [ordinary, serde_json::from_str(&json)?];
    db.append_events(&scope, &events).await?;
    assert_eq!(db.events(&scope).await?, events);
    db.append_events(&scope, &events[..1]).await?;
    assert_eq!(db.conversation(&scope).await?.transcript.events(), &events);
    db.verify().await?;
    db.backup_to(tmp.path().join("snapshot.db")).await
}

#[tokio::test]
async fn unreadable_event_rolls_back_the_delivery() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("runtime");
    let mut events = (0..129)
        .map(|i| {
            mpx_graph::Event::builder()
                .id(format!("event-{i}"))
                .timestamp_ns(i)
                .build()
        })
        .collect::<Vec<_>>();
    // A Rust caller can supply a value deeper than a standalone event can decode.
    let nested = (0..126).fold(serde_json::Value::Null, |value, _| {
        serde_json::Value::Array(vec![value])
    });
    events[128].attributes.insert("data".into(), nested);
    assert!(matches!(
        db.append_events(&scope, &events).await,
        Err(Error::Json(_))
    ));
    assert_eq!(db.events(&scope).await?, []);
    db.verify().await
}

#[tokio::test]
async fn corrupt_event_batches_and_mismatched_ids_are_rejected() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("events.sqlite3");
    let db = Sqlite::open(&path).await?;
    let scope = key("runtime");
    let note = mpx_graph::Event::annotation(
        "note",
        110,
        mpx_graph::Locator::Call { call: "c".into() },
        mpx_graph::Fact::TurnMembership("turn".into()),
    )?;
    db.append_events(&scope, &[note]).await?;
    let mut inspector = inspect(&path).await?;
    sqlx::query("UPDATE event_ids SET external_id='other'")
        .execute(&mut inspector)
        .await?;
    assert!(matches!(
        db.events(&scope).await,
        Err(Error::Invalid("event batch identity mismatch"))
    ));
    sqlx::query("UPDATE event_ids SET external_id='note'")
        .execute(&mut inspector)
        .await?;
    db.verify().await?;
    sqlx::query("UPDATE event_batches SET data=zeroblob(length(data))")
        .execute(&mut inspector)
        .await?;
    assert!(db.events(&scope).await.is_err());
    assert!(db.verify().await.is_err());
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

    let early = mpx_graph::Event::builder()
        .id("early")
        .timestamp_ns(0)
        .build();
    db.append_events(
        &scope,
        &[events[0].clone(), early.clone(), events[128].clone()],
    )
    .await?;
    let mut expected = vec![early];
    expected.extend_from_slice(&events[..129]);
    assert_eq!(db.events(&scope).await?, expected);

    events[128].name = Some("changed".into());
    assert!(matches!(
        db.append_events(&scope, &events[..129]).await,
        Err(Error::Conflict(_))
    ));
    assert_eq!(db.events(&scope).await?, expected);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the backup contract verifies retained history evidence and blob pins together"
)]
async fn backup_preserves_history_evidence_and_separate_blob_pins() -> mpx_store::Result<()> {
    use mpx_store::{AnnotationRecord, AnnotationTarget, OtlpArchive, RawBody, RawExchange};
    let tmp = tempfile::tempdir()?;
    let db = Sqlite::open(tmp.path().join("live.db")).await?;
    let scope = key("owner");
    let bytes = b"repeat me".repeat(4096);
    let mut b = bundle(&scope, "one", 1, vec![Message::text(Role::User, "hello")]);
    let c = b.call.as_mut().unwrap();
    c.request.tools = [transcript_tool()].into();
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
    assert_eq!(stats.blob_count, 6);
    assert_eq!(stats.pending_blobs, 1);
    assert!(stats.blob_original_bytes >= stats.blob_referenced_bytes);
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

fn image(reference: &mpx_model::BlobReference) -> Block {
    Block::Image(mpx_model::ImageBlock::new(mpx_model::MediaSource::blob(
        reference.clone(),
    )))
}

#[tokio::test]
async fn media_edges_follow_shared_inputs_and_each_output_across_pruning() -> mpx_store::Result<()>
{
    use mpx_graph::CallOutcome;
    use mpx_model::{ModelResponse, NativeBlock, ToolOutput};

    let tmp = tempfile::tempdir()?;
    let db = Sqlite::open(tmp.path().join("media.db")).await?;
    let scope = key("owner");
    let input = db.put_blob("owner", b"input", "image/png", None).await?;
    let output = db.put_blob("owner", b"output", "image/png", None).await?;
    let replay = db.put_blob("owner", b"replay", "image/png", None).await?;
    let result = Block::tool_result(
        "read",
        ToolOutput::content(vec![image(&input), image(&input)]).unwrap(),
    );
    let prompt = Message::new(Role::Tool, [result]);
    let mut first = bundle(&scope, "first", 1, vec![prompt.clone()]);
    first.call.as_mut().unwrap().outcome = CallOutcome::Complete {
        response: ModelResponse::builder().content([image(&output)]).build(),
        reply: Some(Message::new(
            Role::Assistant,
            [Block::Native(
                NativeBlock::new(Protocol::Responses, serde_json::json!({}))
                    .with_fallback(vec![image(&replay)]),
            )],
        )),
    };
    let next = bundle(&scope, "next", 2, vec![prompt, Message::user("next")]);
    db.ingest(vec![first, next]).await?;
    let snapshot = db.conversation(&scope).await?;
    db.restore(snapshot).await?;
    for item in [&input, &output, &replay] {
        let digest = item.digest.as_deref().unwrap();
        assert!(db.release_blob("owner", digest).await?);
        assert!(!db.release_blob("owner", digest).await?);
        assert!(!db.has_blob("other", digest).await?);
    }
    db.compact().await?;
    assert_eq!(db.storage_stats().await?.pinned_blobs, 0);
    let backup = tmp.path().join("backup.db");
    db.backup_to(&backup).await?;
    let copy = Sqlite::open_read_only(&backup).await?;
    copy.verify().await?;
    let input = input.digest.as_deref().unwrap();
    assert_eq!(db.prune("owner", 2, 1).await?, 1);
    db.checkpoint().await?;
    for item in [&output, &replay] {
        let digest = item.digest.as_deref().unwrap();
        assert!(copy.has_blob("owner", digest).await?);
        assert!(!db.has_blob("owner", digest).await?);
    }
    assert_eq!(
        db.get_blob("owner", input).await?.as_deref(),
        Some(b"input".as_slice())
    );
    db.delete_conversation(&scope).await?;
    db.compact().await?;
    assert!(!db.has_blob("owner", input).await?);
    assert_eq!(db.storage_stats().await?.blob_count, 0);
    let mut inspector = inspect(&backup).await?;
    sqlx::query("DELETE FROM call_media")
        .execute(&mut inspector)
        .await?;
    assert!(matches!(
        copy.verify().await,
        Err(Error::Invalid("call media references do not match outcome"))
    ));
    sqlx::query("DELETE FROM message_media")
        .execute(&mut inspector)
        .await?;
    assert!(matches!(
        copy.verify().await,
        Err(Error::Invalid(
            "message media references do not match content"
        ))
    ));
    Ok(())
}

#[tokio::test]
async fn only_canonical_local_media_paths_retain_uploads() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let mut references = Vec::new();
    let mut digests = Vec::new();
    for (i, prefix) in ["blobs/sha256", "https://example.org", "blobs/invalid"]
        .iter()
        .enumerate()
    {
        let mut reference = db
            .put_blob("owner", &[u8::try_from(i).unwrap()], "image/png", None)
            .await?;
        let digest = reference.digest.take().unwrap();
        let hex = digest.strip_prefix("urn:sha256:").unwrap();
        reference.uri = Some(format!("{prefix}/{}/{hex}", &hex[..2]));
        references.push(image(&reference));
        digests.push(digest);
    }
    db.ingest(vec![bundle(
        &scope,
        "one",
        1,
        vec![Message::new(Role::User, references)],
    )])
    .await?;
    for digest in &digests {
        assert!(db.release_blob("owner", digest).await?);
    }
    db.compact().await?;
    assert_eq!(db.get_blob("owner", &digests[0]).await?, Some(vec![0]));
    for digest in &digests[1..] {
        assert!(!db.has_blob("owner", digest).await?);
    }
    db.verify().await?;
    Ok(())
}

#[tokio::test]
async fn restored_media_can_arrive_late_without_exposing_internal_or_other_owner_bytes()
-> mpx_store::Result<()> {
    use mpx_graph::{CallOutcome, MessageGraph};
    use mpx_model::ModelResponse;
    use mpx_store::{Conversation, RawBody, RawExchange};

    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let bytes = b"same bytes";
    let upload = db.put_blob("other", bytes, "image/png", None).await?;
    let digest = upload.digest.as_deref().unwrap();
    let mut raw = bundle(&scope, "raw", 1, vec![]);
    raw.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: bytes.to_vec(),
            complete: true,
        }),
        response: None,
    });
    db.ingest(vec![raw]).await?;
    let mut call = bundle(&scope, "partial", 2, vec![]).call.unwrap();
    call.outcome = CallOutcome::Interrupted {
        partial: Some(ModelResponse::builder().content([image(&upload)]).build()),
        error: None,
    };
    db.restore(Conversation {
        key: scope.clone(),
        transcript: MessageGraph::from_calls(&scope.conversation, [call])?,
    })
    .await?;
    assert!(db.get_blob("owner", digest).await?.is_none());
    assert!(db.release_blob("other", digest).await?);
    db.compact().await?;
    assert!(!db.has_blob("other", digest).await?);
    db.put_blob("owner", bytes, "image/png", None).await?;
    assert!(db.release_blob("owner", digest).await?);
    db.compact().await?;
    assert_eq!(
        db.get_blob("owner", digest).await?.as_deref(),
        Some(bytes.as_slice())
    );
    db.verify().await?;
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
    use mpx_graph::{CallMetrics, MessageGraph};
    use mpx_store::Conversation;

    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let mut b = bundle(&scope, "big", 1, vec![]);
    let graph = MessageGraph::from_calls(&scope.conversation, [b.call.clone().unwrap()])?;
    b.request.event.observed_at = u64::MAX;
    assert!(matches!(db.ingest(vec![b]).await, Err(Error::Invalid(_))));
    let metrics = CallMetrics::builder().started_at_ns(u64::MAX).build();
    let snapshot = Conversation {
        key: scope,
        transcript: graph.with_call_metrics([("big".into(), metrics)].into()),
    };
    assert!(matches!(db.restore(snapshot).await, Err(Error::Invalid(_))));
    assert_eq!(db.conversations("owner", None, 10).await?, []);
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
    use mpx_model::{Diagnostic, DiagnosticKind, DiagnosticStage};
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
