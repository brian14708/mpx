//! SQLite persistence and backend contracts.

use std::{
    path::PathBuf,
    process::{Command, Stdio},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use mpx_protocol::{ContentBlock, Message, ModelRequest, ModelResponse, Role, TokenLogprob};
use mpx_store::{
    AtifMode, AttemptLog, Bundle, CallOutcome, CallRecord, CompactCall, ConversationKey, Cursor,
    Error, Event, HttpHeader, HttpMetadata, Outcome, RawBody, RawExchange, ReadLimits, Recorder,
    RecorderConfig, RequestLog, RequestQuery, Sqlite, StoreBackend, TraceContext, UsageSummary,
    import_jsonl, restore_atif, write_bundle,
};
#[cfg(feature = "parquet")]
use parquet::{
    file::reader::{FileReader as _, SerializedFileReader},
    record::{Row, RowAccessor as _},
};
use sha2::{Digest as _, Sha256};
use tokio::io::{AsyncWriteExt as _, BufReader, duplex};

fn key(owner: &str) -> ConversationKey {
    ConversationKey {
        owner: owner.to_owned(),
        conversation: "chat".to_owned(),
    }
}

fn bundle(scope: &ConversationKey, id: &str, sequence: u64, messages: Vec<Message>) -> Bundle {
    let event = Event {
        started_at: sequence,
        observed_at: sequence + 1,
        duration_ns: 1,
        time_to_first_token_ns: None,
        time_per_output_token_ns: None,
        protocol: Some("responses".into()),
        operation: Some("generate".into()),
        provider: None,
        model: Some("example".into()),
        response_model: None,
        service_tier: None,
        http: HttpMetadata {
            status: Some(200),
            ..Default::default()
        },
        outcome: Outcome::Complete,
        error: None,
        streaming: false,
        usage: mpx_protocol::Usage::default(),
        cost: None,
        trace: None,
        attributes: std::collections::BTreeMap::new(),
        source: None,
    };
    let call = CallRecord::builder()
        .id(id)
        .sequence(sequence)
        .request(
            ModelRequest::builder()
                .model("example")
                .messages(messages)
                .build(),
        )
        .outcome(CallOutcome::complete(
            ModelResponse::builder()
                .id(format!("resp-{id}"))
                .model("example")
                .content(vec![ContentBlock::text("ok")])
                .build(),
        ))
        .build();
    Bundle {
        request: RequestLog {
            owner: scope.owner.clone(),
            request_id: id.to_owned(),
            conversation: Some(scope.clone()),
            event: event.clone(),
            diagnostics: Vec::new(),
            transcript_omission: None,
            raw: None,
            raw_omission: None,
        },
        attempts: vec![AttemptLog {
            ordinal: 0,
            estimate: None,
            event,
            sent_tier: None,
            cache_write_hint: mpx_protocol::CacheWriteHint::default(),
            usage_incomplete: false,
            raw: None,
            raw_omission: None,
        }],
        call: Some(call),
    }
}

#[tokio::test]
async fn conversation_call_timestamps_include_only_matching_calls() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let scope = key("owner");
    let mut captured = bundle(&scope, "captured", 1, vec![]);
    captured.request.event.observed_at = u64::MAX;
    let mut uncaptured = bundle(&scope, "uncaptured", 2, vec![]);
    uncaptured.call = None;
    let other_scope = ConversationKey {
        conversation: "unrelated".to_owned(),
        ..scope.clone()
    };
    db.ingest(vec![
        captured,
        uncaptured,
        bundle(&key("other"), "captured", 3, vec![]),
        bundle(&other_scope, "another", 4, vec![]),
    ])
    .await?;
    assert_eq!(
        db.conversation_call_timestamps(&scope).await?,
        vec![("captured".to_owned(), u64::MAX)]
    );
    Ok(())
}

#[tokio::test]
async fn session_pages_require_a_non_title_generation_request() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let request = |session: &str, id: &str, sequence, metadata: Option<&str>| {
        let scope = ConversationKey {
            conversation: session.to_owned(),
            ..key("owner")
        };
        let mut record = bundle(&scope, id, sequence, vec![]);
        record.request.event.http.request_headers = metadata.map(|value| {
            vec![HttpHeader {
                name: "x-codex-turn-metadata".into(),
                value: value.to_owned(),
            }]
        });
        record
    };
    let non_generation = |session, id, sequence, operation: &str| {
        let mut record = request(session, id, sequence, None);
        record.request.event.operation = Some(operation.into());
        record.request.event.model = None;
        record.call = None;
        record.attempts.clear();
        record
    };
    let title = Some(r#"{"thread_source":"thread_title"}"#);
    let mut failed_generation = request(
        "normal",
        "normal",
        1,
        Some("malformed thread_title metadata"),
    );
    failed_generation.request.event.outcome = Outcome::Error;
    failed_generation.request.event.http.status = Some(400);
    failed_generation.call = None;
    failed_generation.attempts.clear();
    db.ingest(vec![
        failed_generation,
        request("mixed", "mixed-main", 2, None),
        request("mixed", "mixed-title", 3, title),
        non_generation("mixed", "mixed-list", 4, "list_models"),
        request("title-only", "title-only", 5, title),
        non_generation("discovery-only", "list-only", 6, "list_models"),
        non_generation("discovery-only", "get-only", 7, "get_model"),
        non_generation("count-only", "count-only", 8, "count_tokens"),
    ])
    .await?;

    let first = db.session_summaries("owner", None, 1).await?;
    assert_eq!(first[0].id, "mixed");
    assert_eq!(first[0].model.as_deref(), Some("example"));
    assert_eq!(first[0].requests, 3);
    let second = db
        .session_summaries("owner", Some((4, "mixed".into())), 1)
        .await?;
    assert_eq!(second[0].id, "normal");
    let newer = db
        .newer_session_summaries("owner", (1, "normal".into()), 2)
        .await?;
    assert_eq!(newer, first);
    assert_eq!(db.conversations("owner", None, 10).await?.len(), 5);
    assert!(db.request("owner", "list-only").await?.is_some());
    Ok(())
}

#[tokio::test]
async fn scored_transcripts_round_trip_through_store_and_jsonl() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let scope = key("owner");
    let mut complete = bundle(&scope, "complete", 1, vec![]);
    let mut interrupted = bundle(&scope, "interrupted", 2, vec![]);
    let complete_call = complete.call.as_mut().unwrap();
    complete_call.request.sampling.temperature = Some(0.999_396_034_805_241_1);
    let CallOutcome::Complete { response, .. } = &mut complete_call.outcome else {
        unreachable!()
    };
    response.logprobs.insert(
        0,
        vec![TokenLogprob::builder().token("ok").logprob(-0.125).build()],
    );
    interrupted.call.as_mut().unwrap().outcome = CallOutcome::Interrupted {
        partial: Some(response.clone()),
        error: None,
    };
    db.ingest(vec![complete.clone(), interrupted.clone()])
        .await?;
    let limits = ReadLimits::default();
    assert_eq!(db.call(&scope, "complete", limits).await?, complete.call);
    assert_eq!(
        db.conversation(&scope, limits).await?.call("interrupted")?,
        interrupted.call
    );

    let bundles = db.bundles("owner", RequestQuery::default(), limits).await?;
    assert_eq!(bundles, vec![interrupted, complete]);
    let mut jsonl = Vec::new();
    for bundle in &bundles {
        write_bundle(&mut jsonl, bundle)?;
    }
    let imported = Sqlite::memory()?;
    let (mut writer, reader) = duplex(64);
    let mut reader = BufReader::new(reader);
    let ((), count) = tokio::try_join!(
        async move { writer.write_all(&jsonl).await.map_err(Error::from) },
        import_jsonl(&imported, "owner", &mut reader)
    )?;
    assert_eq!(count, 2);
    assert_eq!(
        imported
            .bundles("owner", RequestQuery::default(), limits)
            .await?,
        bundles
    );
    Ok(())
}

#[tokio::test]
async fn branch_budget_includes_headers_call_and_nodes() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let scope = key("owner");
    let selected = bundle(&scope, "one", 1, vec![Message::text(Role::User, "hi")]);
    let other = bundle(&scope, "two", 2, vec![]);
    let (call, nodes) = CompactCall::split(selected.call.clone().unwrap())?;
    let (other_call, _) = CompactCall::split(other.call.clone().unwrap())?;
    let bytes = serde_json::to_vec(&call.header)?.len()
        + serde_json::to_vec(&other_call.header)?.len()
        + serde_json::to_vec(&call)?.len()
        + serde_json::to_vec(&nodes[0].message)?.len();
    db.ingest(vec![selected.clone(), other]).await?;
    let limits = ReadLimits { rows: 2, bytes };
    assert_eq!(
        db.branch(&scope, "one", limits).await?.call("one")?,
        selected.call
    );
    assert!(matches!(
        db.branch(
            &scope,
            "one",
            ReadLimits {
                bytes: bytes - 1,
                ..limits
            }
        )
        .await,
        Err(Error::Limit(_))
    ));
    Ok(())
}

#[tokio::test]
async fn summaries_preserve_typed_usage_and_request_pagination() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let scope = key("owner");
    let mut older = bundle(&scope, "a-old", 2, vec![]);
    older.call = None;
    older.request.event.usage.cached_input_tokens = Some(0);
    let newer = bundle(&scope, "new", 2, vec![]);
    db.ingest(vec![older.clone(), newer.clone()]).await?;
    let query = RequestQuery {
        conversation: Some(scope),
        cursor: Some(Cursor {
            started_at: newer.request.event.started_at,
            request_id: newer.request.request_id,
        }),
        ..RequestQuery::default()
    };
    let summaries = db.request_summaries("owner", query.clone()).await?;
    assert_eq!(summaries.len(), 1);
    let summary = &summaries[0];
    assert_eq!(summary.request_id, older.request.request_id);
    assert_eq!(summary.usage, older.request.event.usage);
    assert_eq!(summary.outcome, Outcome::Complete);
    assert!(!summary.has_call);
    assert!(matches!(
        db.request_summaries("other", query).await,
        Err(Error::Invalid("conversation owner mismatch"))
    ));
    Ok(())
}

#[tokio::test]
async fn summaries_preserve_recorded_costs() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let unavailable = mpx_store::CostSummary {
        unavailable: 1,
        ..mpx_store::CostSummary::default()
    };
    let mut rejected = bundle(&key("owner"), "rejected", 1, vec![]);
    rejected.request.event.cost = Some(unavailable.clone());
    rejected.attempts[0].event.http.status = Some(400);
    rejected.attempts[0].event.cost = Some(unavailable.clone());
    db.ingest(vec![rejected.clone()]).await?;

    let query = RequestQuery::default();
    let summaries = db.request_summaries("owner", query.clone()).await?;
    assert_eq!(summaries[0].cost.as_ref(), Some(&unavailable));
    let usage = db.usage_summary("owner", query).await?;
    assert_eq!(usage.cost, unavailable);

    assert_eq!(
        db.gateway_request("owner", "rejected").await?,
        Some(rejected.request.clone())
    );
    assert!(db.gateway_request("other", "rejected").await?.is_none());
    assert_eq!(
        db.request_metadata("owner", "rejected").await?,
        Some((rejected.request, rejected.attempts))
    );
    Ok(())
}

#[tokio::test]
async fn bundle_export_pages_through_one_owners_trace() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let owner = key("owner");
    let trace_id = [7; 16];
    let traced = |scope: &ConversationKey, id, started| {
        let mut record = bundle(scope, id, started, vec![]);
        record.request.event.trace = Some(TraceContext {
            trace_id,
            span_id: None,
            flags: 0,
        });
        record
    };
    let first = traced(&owner, "b", 2);
    let second = traced(&owner, "a", 2);
    db.ingest(vec![
        first.clone(),
        second.clone(),
        traced(&key("other"), "other", 3),
        bundle(&owner, "untraced", 3, vec![]),
    ])
    .await?;
    let mut query = RequestQuery {
        trace_id: Some(trace_id),
        limit: 1,
        ..RequestQuery::default()
    };
    assert_eq!(
        db.bundles("owner", query.clone(), ReadLimits::default())
            .await?,
        vec![first]
    );
    query.cursor = Some(Cursor {
        started_at: 2,
        request_id: "b".to_owned(),
    });
    assert_eq!(
        db.bundles("owner", query, ReadLimits::default()).await?,
        vec![second]
    );
    Ok(())
}

#[tokio::test]
async fn usage_summary_counts_requests_once_and_preserves_missing_usage() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let owner = key("owner");
    let mut first = bundle(&owner, "first", 1, vec![]);
    first.request.event.usage.input_tokens = Some(u64::MAX);
    first.request.event.usage.cached_input_tokens = Some(0);
    first.attempts[0].event.usage.input_tokens = Some(10);
    let mut second = bundle(&owner, "second", 2, vec![]);
    second.request.event.outcome = Outcome::Error;
    second.request.event.usage.input_tokens = Some(1);
    let later = bundle(&owner, "later", 3, vec![]);
    let other = bundle(&key("other"), "first", 1, vec![]);
    db.ingest(vec![first, second, later, other]).await?;

    let query = RequestQuery {
        before: Some(3),
        limit: 1,
        model: Some("example".into()),
        ..RequestQuery::default()
    };
    assert_eq!(
        db.usage_summary("owner", query).await?,
        UsageSummary {
            requests: 2,
            complete: 1,
            errors: 1,
            input_tokens: Some(u128::from(u64::MAX) + 1),
            cache_read_tokens: Some(0),
            ..UsageSummary::default()
        }
    );
    assert_eq!(
        db.usage_summary("unknown", RequestQuery::default()).await?,
        UsageSummary::default()
    );
    Ok(())
}

#[tokio::test]
async fn jsonl_round_trip_checks_export_and_import_limits() -> mpx_store::Result<()> {
    const MAX_LINE_BYTES: usize = 64 * 1024 * 1024 + b"{\"version\":1,\"bundle\":}\r\n".len();
    let db = Sqlite::memory()?;
    let mut record = bundle(&key("owner"), "id", 1, vec![]);
    record.call = None;
    record.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: vec![0, 255],
            complete: true,
        }),
        response: None,
    });
    record.attempts[0].raw = Some(RawExchange {
        request: None,
        response: Some(RawBody {
            bytes: vec![128; 512],
            complete: false,
        }),
    });
    let bytes = serde_json::to_vec(&record)?.len();
    db.ingest(vec![record.clone()]).await?;
    let mut changed_body = record.clone();
    changed_body.attempts[0]
        .raw
        .as_mut()
        .unwrap()
        .response
        .as_mut()
        .unwrap()
        .complete = true;
    assert!(matches!(
        db.ingest(vec![changed_body]).await,
        Err(Error::Conflict(_))
    ));
    let limits = ReadLimits {
        bytes,
        ..ReadLimits::default()
    };
    let query = RequestQuery::default();
    assert!(matches!(
        db.bundles(
            "owner",
            query.clone(),
            ReadLimits {
                bytes: bytes - 1,
                ..limits
            }
        )
        .await,
        Err(Error::Limit("export bytes"))
    ));
    let exported = db.bundles("owner", query, limits).await?;
    assert_eq!(exported, [record]);
    let mut jsonl = Vec::new();
    write_bundle(&mut jsonl, &exported[0])?;
    assert_eq!(jsonl.pop(), Some(b'\n'));
    // Exercise the line limit without serializing a maximum-size bundle.
    jsonl.resize(MAX_LINE_BYTES - 2, b' ');
    jsonl.extend_from_slice(b"\r\n");

    let imported = Sqlite::memory()?;
    assert_eq!(
        import_jsonl(&imported, "owner", &mut jsonl.as_slice()).await?,
        1
    );
    assert_eq!(
        imported
            .bundles("owner", RequestQuery::default(), limits)
            .await?,
        exported
    );

    jsonl.insert(MAX_LINE_BYTES - 2, b' ');
    assert!(matches!(
        import_jsonl(&imported, "owner", &mut jsonl.as_slice()).await,
        Err(Error::Line { line: 1, source })
            if matches!(*source, Error::Limit("JSON Lines record"))
    ));
    Ok(())
}

#[tokio::test]
async fn shared_paths_support_exact_queries_and_pruning() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let scope = key("owner");
    let a = Message::text(Role::User, "first");
    let b = Message::text(Role::Assistant, "ok");
    let c = Message::text(Role::User, "next");
    let mut first = bundle(&scope, "a", 1, vec![a.clone()]);
    first.request.event.source = Some(mpx_store::LogSource {
        scope_name: "test".into(),
        resource: [("typed".into(), serde_json::json!([1, 2]))].into(),
        ..Default::default()
    });
    first.attempts[0]
        .event
        .source
        .clone_from(&first.request.event.source);
    let second = bundle(&scope, "b", 2, vec![a, b, c]);
    db.ingest(vec![second.clone(), first.clone()]).await?;
    db.ingest(vec![first.clone()]).await?;
    let graph = db.conversation(&scope, ReadLimits::default()).await?;
    assert_eq!(graph.nodes.len(), 3);
    assert_eq!(
        db.call(&scope, "b", ReadLimits::default()).await?,
        second.call
    );
    assert_eq!(db.request("other", "b").await?, None);
    assert_eq!(db.request("owner", "b").await?.unwrap().1, second.attempts);
    let rows = db
        .requests(
            "owner",
            RequestQuery {
                since: Some(1),
                cursor: Some(Cursor {
                    started_at: 2,
                    request_id: "b".into(),
                }),
                ..Default::default()
            },
        )
        .await?;
    assert_eq!(rows, vec![first.request.clone()]);
    let selected = db.branch(&scope, "b", ReadLimits::default()).await?;
    let branch = graph.atif("b", AtifMode::Branch)?;
    assert_eq!(selected.atif("b", AtifMode::Branch)?, branch);
    assert_eq!(branch["steps"].as_array().unwrap().len(), 4);
    assert_eq!(selected.calls.len(), 1);
    let bundles = db
        .bundles("owner", RequestQuery::default(), ReadLimits::default())
        .await?;
    assert_eq!(bundles, vec![second, first]);
    assert_eq!(db.conversations("owner", None, 10).await?[0].started_at, 2);
    assert_eq!(db.prune("owner", 2, 100).await?, 1);
    db.checkpoint().await?;
    assert_eq!(
        db.conversation(&scope, ReadLimits::default())
            .await?
            .nodes
            .len(),
        3
    );
    assert_eq!(db.prune("owner", 3, 100).await?, 1);
    db.checkpoint().await?;
    assert!(
        db.conversation(&scope, ReadLimits::default())
            .await?
            .nodes
            .is_empty()
    );
    Ok(())
}

#[tokio::test]
async fn pruning_a_large_graph_defers_cleanup_and_allows_revival() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path)?;
    let scope = key("owner");
    let message = Message::text(Role::User, "message");
    db.ingest(vec![bundle(&scope, "old", 1, vec![message.clone(); 1027])])
        .await?;
    assert_eq!(db.prune("owner", 2, 1).await?, 1);
    let inspector = rusqlite::Connection::open(&path)?;
    let nodes: i64 = inspector.query_row("SELECT count(*) FROM nodes", [], |row| row.get(0))?;
    assert_eq!(nodes, 3);
    assert_eq!(db.storage_stats().await?.pending_nodes, 1);
    assert_eq!(db.conversations("owner", None, 10).await?, []);
    assert!(
        db.conversation(&scope, ReadLimits { rows: 0, bytes: 0 })
            .await?
            .nodes
            .is_empty()
    );

    let reopened = Sqlite::open(&path)?;
    let revived = bundle(&scope, "new", 2, vec![message; 2]);
    reopened.ingest(vec![revived.clone()]).await?;
    reopened.checkpoint().await?;
    assert_eq!(reopened.storage_stats().await?.pending_nodes, 0);
    assert_eq!(reopened.conversations("owner", None, 10).await?.len(), 1);
    assert_eq!(
        reopened.call(&scope, "new", ReadLimits::default()).await?,
        revived.call
    );
    assert_eq!(reopened.prune("owner", 3, 1).await?, 1);
    let scopes: i64 =
        inspector.query_row("SELECT count(*) FROM conversations", [], |row| row.get(0))?;
    assert_eq!(scopes, 0);
    Ok(())
}

#[tokio::test]
async fn reversible_atif_recovers_submitted_calls_in_a_new_scope() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let source = key("source");
    let destination = ConversationKey {
        owner: "destination".into(),
        conversation: "imported".into(),
    };
    let prompt = Message::text(Role::User, "original prompt");
    let bundles = [
        bundle(&source, "main", 1, vec![prompt.clone()]),
        bundle(
            &source,
            "fork",
            2,
            vec![prompt, Message::text(Role::User, "fork prompt")],
        ),
    ];
    db.ingest(bundles.to_vec()).await?;

    let limits = ReadLimits::default();
    let mut snapshot = db.conversation(&source, limits).await?;
    let document = snapshot.atif("main", AtifMode::Reversible)?;
    let encoded = serde_json::to_vec(&document)?;
    restore_atif(&db, destination.clone(), encoded.as_slice(), limits).await?;

    assert_eq!(db.conversation(&source, limits).await?, snapshot);
    snapshot.key = destination.clone();
    assert_eq!(db.conversation(&destination, limits).await?, snapshot);
    for bundle in bundles {
        let id = &bundle.request.request_id;
        assert_eq!(
            db.call(&destination, id, limits).await?,
            bundle.call,
            "restored call {id}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn restores_and_imports_are_atomic_on_conflicts() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let scope = key("owner");
    let first = bundle(&scope, "same", 1, vec![Message::text(Role::User, "old")]);
    db.ingest(vec![first.clone()]).await?;
    let snapshot = db.conversation(&scope, ReadLimits::default()).await?;
    let other = key("other");
    let mut restore = snapshot;
    restore.key = other.clone();
    db.restore(restore.clone(), ReadLimits::default()).await?;
    db.restore(restore, ReadLimits::default()).await?;
    let conflict = bundle(
        &other,
        "same",
        1,
        vec![Message::text(Role::User, "updated")],
    );
    let extra = bundle(&other, "separate", 2, vec![]);
    assert!(matches!(
        db.ingest(vec![extra, conflict]).await,
        Err(Error::Conflict(_))
    ));
    assert_eq!(
        db.requests("other", RequestQuery::default()).await?,
        Vec::new()
    );
    let mut jsonl = Vec::new();
    write_bundle(&mut jsonl, &first)?;
    assert_eq!(import_jsonl(&db, "owner", &mut jsonl.as_slice()).await?, 1);
    Ok(())
}

#[tokio::test]
async fn recorder_shutdown_drains_partial_batch() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    assert!(recorder.try_record(bundle(&key("owner"), "req", 1, Vec::new())));
    assert_eq!(recorder.shutdown().await.committed, 1);
    assert!(db.request("owner", "req").await?.is_some());
    Ok(())
}

#[tokio::test]
async fn committed_calls_survive_reopen() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let scope = key("owner");
    let logged = bundle(
        &scope,
        "saved",
        1,
        vec![Message::text(Role::User, "content")],
    );
    {
        let db = Sqlite::open(&path)?;
        db.ingest(vec![logged.clone()]).await?;
        db.checkpoint().await?;
    }
    let reopened = Sqlite::open(&path)?;
    assert_eq!(
        reopened
            .call(&scope, "saved", ReadLimits::default())
            .await?,
        logged.call
    );
    Ok(())
}

#[tokio::test]
async fn common_prefix_storage_grows_with_distinct_positions() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let scope = key("owner");
    let mut history = Vec::new();
    let mut records = Vec::new();
    for turn in 1..=64 {
        history.push(Message::text(Role::User, format!("step {turn}")));
        records.push(bundle(&scope, &turn.to_string(), turn, history.clone()));
    }
    db.ingest(records).await?;
    let snapshot = db.conversation(&scope, ReadLimits::default()).await?;
    assert_eq!(snapshot.nodes.len(), 64);
    assert_eq!(snapshot.call("64")?.unwrap().request.messages, history);
    assert_eq!(
        db.call(&scope, "64", ReadLimits::default()).await?,
        snapshot.call("64")?
    );
    let limits = ReadLimits {
        rows: 64,
        ..ReadLimits::default()
    };
    assert_eq!(db.call(&scope, "63", limits).await?, snapshot.call("63")?);
    assert!(matches!(
        db.call(&scope, "64", limits).await,
        Err(Error::Limit(_))
    ));
    assert_eq!(db.storage_stats().await?.pending_nodes, 0);
    Ok(())
}

#[tokio::test]
async fn log_only_requests_do_not_acquire_restored_transcripts() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let scope = key("owner");
    let previous = bundle(&scope, "shared", 1, vec![]);
    let mut observed = previous.clone();
    observed.call = None;
    observed.request.transcript_omission = Some("projection".into());
    let duplicate = Sqlite::memory()?;
    duplicate.ingest(vec![previous.clone()]).await?;
    let conversation = duplicate
        .conversation(&scope, ReadLimits::default())
        .await?;
    db.restore(conversation, ReadLimits::default()).await?;
    db.ingest(vec![observed.clone()]).await?;
    assert_eq!(
        db.bundles("owner", RequestQuery::default(), ReadLimits::default())
            .await?,
        vec![observed]
    );
    assert_eq!(db.prune("owner", 2, 100).await?, 1);
    assert_eq!(
        db.call(&scope, "shared", ReadLimits::default()).await?,
        previous.call
    );
    Ok(())
}

#[cfg(feature = "conformance")]
#[tokio::test]
async fn conforms_to_backend_contract() -> mpx_store::Result<()> {
    mpx_store::conformance::check(&Sqlite::memory()?).await
}

#[tokio::test]
async fn sqlite_stores_jsonb_metadata_and_zstd_transcripts() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("jsonb.sqlite3");
    let scope = key("jsonb");
    let record = bundle(
        &scope,
        "first",
        1,
        vec![Message::text(Role::User, "hello ".repeat(1024))],
    );
    let db = Sqlite::open(&path)?;
    db.ingest(vec![record.clone()]).await?;

    let inspector = rusqlite::Connection::open(&path)?;
    let version: i32 = inspector.pragma_query_value(None, "user_version", |row| row.get(0))?;
    assert_eq!(version, mpx_store::SCHEMA_VERSION);
    let valid_jsonb: i64 = inspector.query_row(
        "SELECT sum(json_valid(value, 8)) FROM (
            SELECT payload AS value FROM requests
            UNION ALL SELECT cache_writes FROM requests
            UNION ALL SELECT payload FROM attempts
            UNION ALL SELECT header FROM calls
        )",
        [],
        |row| row.get(0),
    )?;
    assert_eq!(valid_jsonb, 4);
    {
        let mut statement = inspector.prepare(
            "SELECT payload, bytes FROM calls UNION ALL SELECT payload, bytes FROM nodes",
        )?;
        let mut rows = statement.query([])?;
        while let Some(row) = rows.next()? {
            let frame: Vec<u8> = row.get(0)?;
            let bytes = usize::try_from(row.get::<_, i64>(1)?).unwrap();
            let payload = zstd::bulk::decompress(&frame, bytes)?;
            assert_eq!(payload.len(), bytes);
            assert!(serde_json::from_slice::<serde_json::Value>(&payload)?.is_object());
            assert!(frame.len() < bytes);
        }
    }

    let reopened = Sqlite::open(&path)?;
    let snapshot = reopened.conversation(&scope, ReadLimits::default()).await?;
    let read_only = Sqlite::open_read_only(&path)?;
    assert_eq!(
        read_only
            .conversation(&scope, ReadLimits::default())
            .await?,
        snapshot
    );
    let (frame, bytes): (Vec<u8>, i64) =
        inspector.query_row("SELECT payload, bytes FROM calls", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })?;
    let payload = zstd::bulk::decompress(&frame, usize::try_from(bytes).unwrap())?;
    let mut compressor = zstd::bulk::Compressor::new(1)?;
    compressor.include_checksum(true)?;
    let reencoded = compressor.compress(&payload)?;
    assert_ne!(frame, reencoded);
    inspector.execute("UPDATE calls SET payload = ?", [&reencoded])?;
    reopened.restore(snapshot, ReadLimits::default()).await?;
    assert_eq!(
        reopened
            .bundles(&scope.owner, RequestQuery::default(), ReadLimits::default())
            .await?,
        vec![record],
    );
    Ok(())
}

#[test]
fn mismatched_sqlite_version_requires_a_fresh_file() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    drop(Sqlite::open(&path)?);
    let inspector = rusqlite::Connection::open(&path)?;
    for version in [
        0,
        mpx_store::SCHEMA_VERSION - 1,
        mpx_store::SCHEMA_VERSION + 1,
    ] {
        inspector.pragma_update(None, "user_version", version)?;
        assert!(matches!(
            Sqlite::open(&path),
            Err(Error::Invalid(
                "SQLite schema version mismatch, open a fresh database"
            ))
        ));
        assert!(matches!(
            Sqlite::open_read_only(&path),
            Err(Error::Invalid(
                "SQLite schema version mismatch, open a fresh database"
            ))
        ));
        let actual: i32 = inspector.pragma_query_value(None, "user_version", |row| row.get(0))?;
        assert_eq!(actual, version);
    }
    Ok(())
}

#[tokio::test]
async fn deleting_a_conversation_cascades_to_its_requests_and_graph() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path)?;
    let scope = key("owner");
    let mut captured = bundle(
        &scope,
        "captured",
        1,
        vec![Message::text(Role::User, "hello")],
    );
    captured.attempts[0].raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: vec![1, 2, 3],
            complete: true,
        }),
        response: None,
    });
    let mut unscoped = bundle(&scope, "unscoped", 2, vec![]);
    unscoped.request.conversation = None;
    unscoped.call = None;
    db.ingest(vec![captured, unscoped.clone()]).await?;

    assert_eq!(db.delete_conversation(&scope).await?, 1);
    assert_eq!(db.delete_conversation(&scope).await?, 0);
    assert_eq!(
        db.bundles("owner", RequestQuery::default(), ReadLimits::default())
            .await?,
        vec![unscoped]
    );
    let inspector = rusqlite::Connection::open(&path)?;
    let remaining: i64 = inspector.query_row(
        "SELECT (SELECT count(*) FROM conversations) + (SELECT count(*) FROM calls)
              + (SELECT count(*) FROM nodes) + (SELECT count(*) FROM raw_exchanges)
              + (SELECT count(*) FROM attempts) - 1",
        [],
        |row| row.get(0),
    )?;
    assert_eq!(remaining, 0);
    Ok(())
}

#[tokio::test]
async fn raw_bodies_use_adaptive_compression_and_keep_wire_bytes() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path)?;
    let mut record = bundle(&key("owner"), "id", 1, vec![]);
    let incompressible: Vec<u8> = (0_u32..64)
        .flat_map(|seed| Sha256::digest(seed.to_le_bytes()))
        .collect();
    let already_encoded = zstd::bulk::compress(&incompressible, 1)?;
    record.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: vec![b'x'; 4096],
            complete: false,
        }),
        response: Some(RawBody {
            bytes: already_encoded,
            complete: true,
        }),
    });
    record.attempts[0].raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: Vec::new(),
            complete: true,
        }),
        response: None,
    });
    let mut second_attempt = record.attempts[0].clone();
    second_attempt.ordinal = 1;
    second_attempt.raw = Some(RawExchange::default());
    record.attempts.push(second_attempt);
    db.ingest(vec![record.clone()]).await?;
    db.ingest(vec![record.clone()]).await?;

    let inspector = rusqlite::Connection::open(&path)?;
    {
        let mut statement = inspector.prepare(
            "SELECT hex(substr(request_frame, 1, 1)), hex(substr(response_frame, 1, 1))
             FROM raw_exchanges ORDER BY ordinal",
        )?;
        let mut rows = statement.query([])?;
        for (request, response) in [("01", "00"), ("00", ""), ("", "")] {
            let row = rows.next()?.unwrap();
            assert_eq!(row.get::<_, String>(0)?, request);
            assert_eq!(row.get::<_, String>(1)?, response);
        }
        assert!(rows.next()?.is_none());
    }
    let reopened = Sqlite::open(&path)?;
    assert_eq!(
        reopened.request("owner", "id").await?.unwrap(),
        (record.request.clone(), record.attempts.clone())
    );
    assert_eq!(
        reopened
            .bundles("owner", RequestQuery::default(), ReadLimits::default())
            .await?,
        vec![record]
    );
    inspector.execute(
        "UPDATE raw_exchanges SET request_frame = x'ff' WHERE ordinal = -1",
        [],
    )?;
    assert!(matches!(
        db.request("owner", "id").await,
        Err(Error::Invalid("stored raw body frame"))
    ));
    Ok(())
}

#[tokio::test]
async fn repeated_raw_requests_reuse_only_the_preceding_capture() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path)?;
    let scope = key("owner");
    let mut record = bundle(&scope, "id", 1, vec![]);
    let body = vec![b'a'; 1024];
    let changed = vec![b'b'; 1024];
    let request = |bytes: &[u8], complete| RawExchange {
        request: Some(RawBody {
            bytes: bytes.to_vec(),
            complete,
        }),
        response: None,
    };
    record.request.raw = Some(request(&body, false));
    let template = record.attempts.remove(0);
    for (ordinal, raw) in [
        Some(request(&body, true)),
        Some(request(&body, true)),
        None,
        Some(request(&body, true)),
        Some(request(&changed, true)),
        Some(request(&body, true)),
        Some(RawExchange::default()),
        Some(request(&[], false)),
        Some(request(&[], true)),
    ]
    .into_iter()
    .enumerate()
    {
        record.attempts.push(AttemptLog {
            ordinal: u32::try_from(ordinal).unwrap(),
            raw,
            ..template.clone()
        });
    }
    db.ingest(vec![record.clone()]).await?;
    db.ingest(vec![record.clone()]).await?;

    let inspector = rusqlite::Connection::open(&path)?;
    let mut statement = inspector.prepare(
        "SELECT ordinal, request_frame IS NULL, request_complete FROM raw_exchanges ORDER BY ordinal",
    )?;
    let rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, bool>(1)?,
                row.get::<_, Option<bool>>(2)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    assert_eq!(
        rows,
        [
            (-1, false, Some(false)),
            (0, true, Some(true)),
            (1, true, Some(true)),
            (3, false, Some(true)),
            (4, false, Some(true)),
            (5, false, Some(true)),
            (6, true, None),
            (7, false, Some(false)),
            (8, true, Some(true)),
        ]
    );
    assert_eq!(
        db.request("owner", "id").await?,
        Some((record.request.clone(), record.attempts.clone())),
    );
    assert_eq!(
        db.bundles("owner", RequestQuery::default(), ReadLimits::default())
            .await?,
        vec![record]
    );
    assert!(matches!(
        db.bundles(
            "owner",
            RequestQuery::default(),
            ReadLimits {
                rows: 1,
                bytes: 8192
            },
        )
        .await,
        Err(Error::Limit("export bytes"))
    ));

    inspector.execute(
        "UPDATE raw_exchanges SET request_frame = NULL WHERE ordinal = 3",
        [],
    )?;
    assert!(matches!(
        db.request("owner", "id").await,
        Err(Error::Invalid("missing previous raw request body"))
    ));
    Ok(())
}

#[tokio::test]
async fn upstream_request_frames_can_reuse_the_gateway_request() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path)?;
    let mut record = bundle(&key("owner"), "id", 1, vec![]);
    let gateway: Vec<u8> = (0_u32..256)
        .flat_map(|seed| Sha256::digest(seed.to_le_bytes()))
        .collect();
    let mut upstream = gateway.clone();
    upstream[0] ^= 1;
    let request = |bytes: &[u8], complete| {
        Some(RawExchange {
            request: Some(RawBody {
                bytes: bytes.to_vec(),
                complete,
            }),
            response: None,
        })
    };
    record.request.raw = request(&gateway, false);
    record.attempts[0].raw = request(&upstream, true);
    record.attempts.push(AttemptLog {
        ordinal: 1,
        raw: request(&upstream, false),
        ..record.attempts[0].clone()
    });
    db.ingest(vec![record.clone()]).await?;

    let size: i64 = rusqlite::Connection::open(&path)?.query_row(
        "SELECT length(request_frame) FROM raw_exchanges WHERE ordinal = 0",
        [],
        |row| row.get(0),
    )?;
    assert!(usize::try_from(size).unwrap() < upstream.len() / 8);
    let retry = db.request_exchange("owner", "id", Some(1)).await?.unwrap();
    assert_eq!(retry.raw, record.attempts[1].raw);
    assert_eq!(
        db.exchange_body("owner", "id", Some(1), mpx_store::BodyPart::Request)
            .await?,
        retry.raw.unwrap().request
    );
    assert!(
        db.exchange_body("other", "id", Some(1), mpx_store::BodyPart::Request)
            .await?
            .is_none()
    );
    assert!(
        db.exchange_body("owner", "id", Some(1), mpx_store::BodyPart::Response)
            .await?
            .is_none()
    );
    assert_eq!(
        db.request("owner", "id").await?,
        Some((record.request, record.attempts))
    );
    Ok(())
}

#[cfg(feature = "parquet")]
fn archive_price_estimate() -> mpx_store::AttemptCost {
    mpx_store::AttemptCost {
        units: 42,
        partial: false,
        model: "upstream".into(),
        source: "fixture".into(),
        rates: [("cache_write_43200s".into(), 3_000)].into(),
        applied: vec![mpx_store::AppliedRate {
            bucket: "cache_write_43200s".into(),
            tokens: 14,
            inferred_lifetime: true,
        }],
    }
}

#[cfg(feature = "parquet")]
fn archive_row(directory: &std::path::Path, name: &str) -> mpx_store::Result<Row> {
    let reader = SerializedFileReader::new(std::fs::File::open(directory.join(name))?)?;
    let schema_version = mpx_store::SCHEMA_VERSION.to_string();
    let metadata = reader
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .unwrap();
    assert!(
        metadata.iter().any(|entry| {
            entry.key == "schema_version" && entry.value.as_deref() == Some(schema_version.as_str())
        }),
        "{name}"
    );
    let mut rows = reader.get_row_iter(None)?;
    let row = rows.next().unwrap()?;
    assert!(rows.next().is_none(), "{name}");
    Ok(row)
}

#[cfg(feature = "parquet")]
fn column(row: &Row, name: &str) -> usize {
    row.get_column_iter()
        .position(|(field, _)| field == name)
        .unwrap_or_else(|| panic!("missing Parquet column {name}"))
}

#[tokio::test]
#[cfg(feature = "parquet")]
async fn parquet_archive_separates_requests_attempts_and_transcripts() -> mpx_store::Result<()> {
    let db = Sqlite::memory()?;
    let scope = key("owner");
    let mut selected = bundle(
        &scope,
        "selected",
        1,
        vec![Message::text(Role::User, "hello")],
    );
    selected.attempts[0].event.model = Some("upstream".to_owned());
    selected.attempts[0].event.cost = Some(mpx_store::CostSummary {
        units: Some(42),
        complete: 1,
        ..mpx_store::CostSummary::default()
    });
    let estimate = archive_price_estimate();
    selected.attempts[0].estimate = Some(estimate.clone());
    let diagnostic = mpx_protocol::Diagnostic::builder()
        .kind(mpx_protocol::DiagnosticKind::Dropped)
        .protocol(mpx_protocol::Protocol::Responses)
        .path("response.logprobs")
        .message("the client adapter cannot emit token scores")
        .build();
    selected.request.diagnostics.push(diagnostic.clone());
    selected.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: vec![0, 255],
            complete: false,
        }),
        response: None,
    });
    db.ingest(vec![selected, bundle(&key("other"), "other", 2, vec![])])
        .await?;
    let (_, attempts) = db.request("owner", "selected").await?.unwrap();
    assert_eq!(attempts[0].estimate.as_ref(), Some(&estimate));

    let archive = tempfile::tempdir()?;
    db.export_sessions_parquet(archive.path(), &scope.owner, &[&scope.conversation])
        .await?;
    let request = archive_row(archive.path(), "requests.parquet")?;
    assert_eq!(request.get_ulong(column(&request, "attempt_count"))?, 1);
    assert_eq!(
        serde_json::from_str::<Vec<mpx_protocol::Diagnostic>>(
            request.get_string(column(&request, "diagnostics"))?,
        )?,
        [diagnostic],
    );
    assert_eq!(
        request.get_string(column(&request, "final_upstream_model"))?,
        "upstream"
    );
    assert!(request.get_bool(column(&request, "capture_present"))?);
    assert_eq!(
        request.get_bytes(column(&request, "request_body"))?.data(),
        [0, 255]
    );
    assert!(!request.get_bool(column(&request, "request_complete"))?);
    let attempt = archive_row(archive.path(), "attempts.parquet")?;
    assert_eq!(attempt.get_ulong(column(&attempt, "attempt_index"))?, 0);
    assert_eq!(attempt.get_ulong(column(&attempt, "cost_units"))?, 42);
    assert_eq!(
        serde_json::from_str::<mpx_store::AttemptCost>(
            attempt.get_string(column(&attempt, "price_estimate"))?,
        )?,
        estimate,
    );
    assert_eq!(
        attempt.get_string(column(&attempt, "request_id"))?,
        "selected"
    );
    assert!(!attempt.get_bool(column(&attempt, "capture_present"))?);
    let session = archive_row(archive.path(), "sessions.parquet")?;
    assert_eq!(
        session.get_string(column(&session, "session_id"))?,
        &scope.conversation
    );
    let call = archive_row(archive.path(), "calls.parquet")?;
    let message = archive_row(archive.path(), "messages.parquet")?;
    assert_eq!(
        call.get_string(column(&call, "input_tip_id"))?,
        message.get_string(column(&message, "message_id"))?
    );
    Ok(())
}

#[tokio::test]
#[cfg(feature = "parquet")]
async fn parquet_preserves_the_stored_normalized_request_json() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path)?;
    let scope = key("owner");
    db.ingest(vec![bundle(&scope, "id", 1, vec![])]).await?;
    let snapshot = db.conversation(&scope, ReadLimits::default()).await?;
    let mut call = serde_json::to_value(&snapshot.calls["id"])?;
    call["envelope"]["request"]["reasoning"] = serde_json::json!({"legacy_budget_tokens": 128});
    let expected = call["envelope"]["request"].to_string();
    let payload = serde_json::to_vec(&call)?;
    let frame = zstd::bulk::compress(&payload, zstd::DEFAULT_COMPRESSION_LEVEL)?;
    rusqlite::Connection::open(&path)?.execute(
        "UPDATE calls SET payload = ?, bytes = ? WHERE id = 'id'",
        rusqlite::params![frame, i64::try_from(payload.len()).unwrap()],
    )?;

    db.export_parquet(tmp.path()).await?;
    let row = archive_row(tmp.path(), "calls.parquet")?;
    assert_eq!(
        row.get_string(column(&row, "normalized_request"))?,
        &expected
    );
    Ok(())
}

#[tokio::test]
async fn bundle_export_checks_metadata_limits_before_decoding() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path)?;
    let mut record = bundle(&key("owner"), "id", 1, vec![]);
    record.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: vec![0; 1024],
            complete: true,
        }),
        response: None,
    });
    db.ingest(vec![record]).await?;
    rusqlite::Connection::open(&path)?.execute("UPDATE requests SET payload = jsonb('{}')", [])?;

    let query = RequestQuery::default();
    let limits = ReadLimits::default();
    assert!(matches!(
        db.bundles("owner", query.clone(), ReadLimits { rows: 0, ..limits })
            .await,
        Err(Error::Limit("export rows"))
    ));
    assert!(matches!(
        db.bundles(
            "owner",
            query.clone(),
            ReadLimits {
                bytes: 1024,
                ..limits
            }
        )
        .await,
        Err(Error::Limit("export bytes"))
    ));
    assert!(matches!(
        db.bundles("owner", query, limits).await,
        Err(Error::Json(_))
    ));
    Ok(())
}

fn wait_for(mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "process barrier timed out"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

const FILE_WORKERS: usize = 2;
const REQUESTS_PER_WORKER: u64 = 2;

#[tokio::test]
async fn processes_share_one_file() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let workers = (0..FILE_WORKERS)
        .map(|index| {
            Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "sqlite::shared_file_worker",
                    "--ignored",
                    "--nocapture",
                ])
                .env("MPX_SQLITE_TEST_DIRECTORY", tmp.path())
                .env("MPX_SQLITE_TEST_WORKER", index.to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    wait_for(|| (0..workers.len()).all(|index| tmp.path().join(format!("ready-{index}")).exists()));
    std::fs::write(tmp.path().join("start"), [])?;
    for worker in workers {
        let output = worker.wait_with_output()?;
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let db = Sqlite::open(tmp.path().join("shared.sqlite3"))?;
    let owner = "shared-owner";
    let requests = FILE_WORKERS * usize::try_from(REQUESTS_PER_WORKER).unwrap() + 1;
    assert_eq!(
        db.usage_summary(owner, RequestQuery::default())
            .await?
            .requests,
        requests as u64
    );
    let graph = db.conversation(&key(owner), ReadLimits::default()).await?;
    assert_eq!(graph.calls.len(), requests);
    assert_eq!(graph.nodes.len(), 1);
    Ok(())
}

#[tokio::test]
#[ignore = "spawned by processes_share_one_file"]
async fn shared_file_worker() -> mpx_store::Result<()> {
    let Some(directory) = std::env::var_os("MPX_SQLITE_TEST_DIRECTORY").map(PathBuf::from) else {
        return Ok(());
    };
    let worker = std::env::var("MPX_SQLITE_TEST_WORKER").unwrap();
    std::fs::write(directory.join(format!("ready-{worker}")), [])?;
    wait_for(|| directory.join("start").exists());
    let db = Sqlite::open(directory.join("shared.sqlite3"))?;
    let scope = key("shared-owner");
    let messages = vec![Message::text(Role::User, "shared history")];
    let replay = bundle(&scope, "replay", 1, messages.clone());
    for sequence in 2..2 + REQUESTS_PER_WORKER {
        let id = format!("{worker}-{sequence}");
        let entry = bundle(&scope, &id, sequence, messages.clone());
        db.ingest(vec![replay.clone(), entry.clone()]).await?;
        assert_eq!(
            db.call(&scope, &id, ReadLimits::default()).await?,
            entry.call
        );
    }
    Ok(())
}
