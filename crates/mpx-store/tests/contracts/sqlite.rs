//! SQLite persistence and backend contracts.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use mpx_graph::{CallKind, CallOutcome, CallRecord, ThreadMetadata, snapshot::Snapshot};
use mpx_protocol::{
    ContentBlock, EnumToken, Extra, Message, ModelRequest, ModelResponse, Protocol, Role,
    TokenAlternative, TokenLogprob, Tool,
};
use mpx_store::{
    AttemptLog, Bundle, ConversationKey, Cursor, Error, Event, HttpMetadata, Outcome, RawBody,
    RawExchange, Recorder, RecorderConfig, RequestLog, RequestQuery, Sqlite, StoreBackend,
    TraceContext, UsageSummary,
};
#[cfg(feature = "parquet")]
use parquet::{
    file::reader::{FileReader as _, SerializedFileReader},
    record::{Row, RowAccessor as _},
};
use sha2::{Digest as _, Sha256};
use sqlx::{
    AssertSqlSafe, ConnectOptions as _,
    sqlite::{SqliteConnectOptions, SqliteConnection},
};

async fn inspect(path: &Path) -> mpx_store::Result<SqliteConnection> {
    Ok(SqliteConnectOptions::new().filename(path).connect().await?)
}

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
        stream_end: None,
        usage: mpx_protocol::Usage::default(),
        cost: None,
        trace: None,
        attributes: BTreeMap::new(),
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
            call_kind: Some(CallKind::Turn),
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
    let db = Sqlite::memory().await?;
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
    let db = Sqlite::memory().await?;
    let scope = |session: &str| ConversationKey {
        conversation: session.to_owned(),
        ..key("owner")
    };
    let request = |session, id, sequence| bundle(&scope(session), id, sequence, vec![]);
    let title = |session, id, sequence| {
        let mut record = request(session, id, sequence);
        record.call.as_mut().unwrap().kind = CallKind::Auxiliary;
        record
    };
    let non_generation = |session, id, sequence, operation: &str| {
        let mut record = request(session, id, sequence);
        record.request.event.operation = Some(operation.into());
        record.request.event.model = None;
        record.call = None;
        record.attempts.clear();
        record
    };
    let mut failed_generation = request("normal", "normal", 1);
    failed_generation.request.event.outcome = Outcome::Error;
    failed_generation.request.event.http.status = Some(400);
    failed_generation.call = None;
    failed_generation.attempts.clear();
    let mut omitted_title = title("title-only", "omitted-title", 9);
    omitted_title.call = None;
    omitted_title.request.call_kind = Some(CallKind::Auxiliary);
    omitted_title.request.transcript_omission = Some("size_limit".into());
    let mut main = request("mixed", "mixed-main", 2);
    main.attempts[0].event.model = Some("routed-model".into());
    let mut mixed_title = title("mixed", "mixed-title", 3);
    mixed_title.attempts[0].event.model = Some("title-model".into());
    let mut mixed_count = non_generation("mixed", "mixed-count", 4, "count_tokens");
    mixed_count.request.event.model = Some("count-model".into());
    db.ingest(vec![
        failed_generation,
        omitted_title,
        main,
        mixed_title,
        mixed_count,
        title("title-only", "title-only", 5),
        non_generation("discovery-only", "list-only", 6, "list_models"),
        non_generation("discovery-only", "get-only", 7, "get_model"),
        non_generation("count-only", "count-only", 8, "count_tokens"),
    ])
    .await?;

    let first = db.session_summaries("owner", None, 1).await?;
    assert_eq!(first[0].id, "mixed");
    assert_eq!(first[0].model.as_deref(), Some("routed-model"));
    assert_eq!(first[0].requests, 3);
    let second = db
        .session_summaries("owner", Some((4, "mixed".into())), 1)
        .await?;
    assert_eq!(second[0].id, "normal");
    assert_eq!(second[0].model.as_deref(), Some("example"));
    let newer = db
        .newer_session_summaries("owner", (1, "normal".into()), 2)
        .await?;
    assert_eq!(newer, first);
    assert_eq!(db.conversations("owner", None, 10).await?.len(), 5);
    assert!(db.request("owner", "list-only").await?.is_some());
    let scope = scope("mixed");
    assert_eq!(
        db.session_conversation("owner", "mixed").await?.as_ref(),
        Some(&scope)
    );
    assert_eq!(db.session_conversation("owner", "title-only").await?, None);

    let snapshot = db.conversation(&scope).await?;
    assert_eq!(
        snapshot
            .transcript
            .snapshot()
            .call_path("mixed-title")
            .unwrap()
            .envelope
            .kind,
        CallKind::Auxiliary
    );
    let restored = Sqlite::memory().await?;
    restored.restore(snapshot.clone()).await?;
    assert_eq!(
        restored.conversation(&scope).await?.transcript,
        snapshot.transcript
    );
    Ok(())
}

#[tokio::test]
async fn session_model_tracks_latest_upstream_generation() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let mut initial = bundle(&scope, "initial", 1, vec![]);
    initial.attempts[0].event.model = Some("first-route".into());
    let mut rerouted = bundle(&scope, "rerouted", 2, vec![]);
    rerouted.attempts[0].event.model = Some("retry-route".into());
    let mut latest_attempt = rerouted.attempts[0].clone();
    latest_attempt.ordinal = 1;
    latest_attempt.event.model = Some("latest-route".into());
    rerouted.attempts.push(latest_attempt);
    let mut failed = bundle(&scope, "failed", 3, vec![]);
    failed.request.event.model = Some("client-model".into());
    failed.request.event.outcome = Outcome::Error;
    failed.request.event.http.status = Some(400);
    failed.call = None;
    failed.attempts.clear();
    db.ingest(vec![initial, rerouted, failed]).await?;

    let session = db
        .session_summary("owner", &scope.conversation)
        .await?
        .unwrap();
    assert_eq!(session.model.as_deref(), Some("latest-route"));
    assert_eq!(session.started_at, 3);
    let conversations = db.conversations("owner", None, 10).await?;
    assert_eq!(conversations[0].model, session.model);
    Ok(())
}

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
async fn scored_transcripts_round_trip_through_store() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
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
    assert_eq!(db.call(&scope, "complete").await?, complete.call);
    let snapshot = Snapshot::from_calls(
        &scope.conversation,
        [
            complete.call.clone().unwrap(),
            interrupted.call.clone().unwrap(),
        ],
    )?;
    assert_eq!(
        db.conversation(&scope).await?.transcript.snapshot(),
        &snapshot
    );

    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    assert_eq!(bundles, vec![interrupted, complete]);
    Ok(())
}

#[tokio::test]
async fn summaries_preserve_typed_usage_and_request_pagination() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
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
    let db = Sqlite::memory().await?;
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
    let db = Sqlite::memory().await?;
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
    assert_eq!(db.bundles("owner", query.clone()).await?, vec![first]);
    query.cursor = Some(Cursor {
        started_at: 2,
        request_id: "b".to_owned(),
    });
    assert_eq!(db.bundles("owner", query).await?, vec![second]);
    Ok(())
}

#[tokio::test]
async fn usage_summary_counts_requests_once_and_preserves_missing_usage() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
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
async fn bundle_reads_preserve_raw_exchanges() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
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
    let exported = db.bundles("owner", RequestQuery::default()).await?;
    assert_eq!(exported, [record]);
    Ok(())
}

#[tokio::test]
async fn shared_paths_support_exact_queries_and_pruning() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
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
    let graph = db.conversation(&scope).await?;
    assert_eq!(graph.transcript.snapshot().nodes().count(), 3);
    assert_eq!(db.call(&scope, "b").await?, second.call);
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
    let selected = graph.transcript.thread("b")?.unwrap();
    assert_eq!(selected.messages().len(), 4);
    assert_eq!(
        selected
            .calls()
            .iter()
            .map(|call| call.id)
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    assert_eq!(bundles, vec![second, first]);
    assert_eq!(db.conversations("owner", None, 10).await?[0].started_at, 2);
    assert_eq!(db.prune("owner", 2, 100).await?, 1);
    db.checkpoint().await?;
    assert_eq!(
        db.conversation(&scope)
            .await?
            .transcript
            .snapshot()
            .nodes()
            .count(),
        3
    );
    assert_eq!(db.prune("owner", 3, 100).await?, 1);
    db.checkpoint().await?;
    assert!(
        db.conversation(&scope)
            .await?
            .transcript
            .snapshot()
            .nodes()
            .next()
            .is_none()
    );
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
async fn restores_and_ingests_are_atomic_on_conflicts() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let first = bundle(&scope, "same", 1, vec![Message::text(Role::User, "old")]);
    db.ingest(vec![first.clone()]).await?;
    let snapshot = db.conversation(&scope).await?;
    let other = key("other");
    let mut restore = snapshot;
    restore.key = other.clone();
    db.restore(restore.clone()).await?;
    db.restore(restore).await?;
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
    db.ingest(vec![first]).await?;
    Ok(())
}

#[tokio::test]
async fn recorder_shutdown_drains_partial_batch() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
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
        let db = Sqlite::open(&path).await?;
        db.ingest(vec![logged.clone()]).await?;
        db.checkpoint().await?;
    }
    let reopened = Sqlite::open(&path).await?;
    assert_eq!(reopened.call(&scope, "saved").await?, logged.call);
    Ok(())
}

#[tokio::test]
async fn call_reads_reject_a_mismatched_tip() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let scope = key("owner");
    let db = Sqlite::open(&path).await?;
    db.ingest(vec![bundle(
        &scope,
        "saved",
        1,
        vec![Message::text(Role::User, "content")],
    )])
    .await?;
    sqlx::query("UPDATE calls SET tip = NULL")
        .execute(&mut inspect(&path).await?)
        .await?;

    assert!(matches!(
        db.call(&scope, "saved").await,
        Err(Error::Invalid("call key or tip mismatch"))
    ));
    assert!(matches!(
        db.conversation(&scope).await,
        Err(Error::Invalid("call key or tip mismatch"))
    ));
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
            .call("64")?
            .unwrap()
            .request
            .messages,
        history
    );
    assert_eq!(
        db.call(&scope, "64").await?,
        snapshot.transcript.snapshot().call("64")?
    );
    assert_eq!(db.storage_stats().await?.pending_nodes, 0);
    Ok(())
}

#[tokio::test]
async fn log_only_requests_do_not_acquire_restored_transcripts() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let previous = bundle(&scope, "shared", 1, vec![]);
    let mut observed = previous.clone();
    observed.call = None;
    observed.request.transcript_omission = Some("projection".into());
    let duplicate = Sqlite::memory().await?;
    duplicate.ingest(vec![previous.clone()]).await?;
    let conversation = duplicate.conversation(&scope).await?;
    db.restore(conversation).await?;
    db.ingest(vec![observed.clone()]).await?;
    assert_eq!(
        db.bundles("owner", RequestQuery::default()).await?,
        vec![observed]
    );
    assert_eq!(db.prune("owner", 2, 100).await?, 1);
    assert_eq!(db.call(&scope, "shared").await?, previous.call);
    Ok(())
}

#[cfg(feature = "conformance")]
#[tokio::test]
async fn conforms_to_backend_contract() -> mpx_store::Result<()> {
    mpx_store::conformance::check(&Sqlite::memory().await?).await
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
        user_thread_matches_session: Some(true),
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

fn transcript_tool() -> Tool {
    Tool::function(
        "lookup",
        "Find data",
        serde_json::json!({"type":"object", "properties":{"query":{"type":"string"}}}),
    )
}

async fn read_zstd_json(
    inspector: &mut SqliteConnection,
    sql: &'static str,
) -> mpx_store::Result<serde_json::Value> {
    let (frame, size): (Vec<u8>, i64) = sqlx::query_as(sql).fetch_one(inspector).await?;
    let payload = zstd::bulk::decompress(&frame, usize::try_from(size).unwrap())?;
    Ok(serde_json::from_slice(&payload)?)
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
            .content(vec![ContentBlock::Text {
                text: "keep".into(),
                extra: Some(Extra::new(Protocol::ChatCompletions).with_field("vendor", true)),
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

#[tokio::test]
async fn deleting_a_conversation_cascades_to_its_requests_and_graph() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path).await?;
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
        db.bundles("owner", RequestQuery::default()).await?,
        vec![unscoped]
    );
    let mut inspector = inspect(&path).await?;
    let remaining: i64 = sqlx::query_scalar(
        "SELECT (SELECT count(*) FROM conversations) + (SELECT count(*) FROM calls)
              + (SELECT count(*) FROM nodes) + (SELECT count(*) FROM raw_exchanges)
              + (SELECT count(*) FROM attempts) - 1",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(remaining, 0);
    Ok(())
}

#[tokio::test]
async fn raw_bodies_use_adaptive_compression_and_keep_wire_bytes() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path).await?;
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

    let mut inspector = inspect(&path).await?;
    let rows: Vec<(String, String)> = sqlx::query_as(
        "SELECT hex(substr(request_frame, 1, 1)), hex(substr(response_frame, 1, 1))
         FROM raw_exchanges ORDER BY ordinal",
    )
    .fetch_all(&mut inspector)
    .await?;
    let codecs: Vec<_> = rows
        .iter()
        .map(|(request, response)| (request.as_str(), response.as_str()))
        .collect();
    assert_eq!(codecs, [("01", "00"), ("00", ""), ("", "")]);
    let reopened = Sqlite::open(&path).await?;
    assert_eq!(
        reopened.request("owner", "id").await?.unwrap(),
        (record.request.clone(), record.attempts.clone())
    );
    assert_eq!(
        reopened.bundles("owner", RequestQuery::default()).await?,
        vec![record]
    );
    sqlx::query("UPDATE raw_exchanges SET request_frame = x'ff' WHERE ordinal = -1")
        .execute(&mut inspector)
        .await?;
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
    let db = Sqlite::open(&path).await?;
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

    let mut inspector = inspect(&path).await?;
    let rows: Vec<(i64, bool, Option<bool>)> = sqlx::query_as(
        "SELECT ordinal, request_frame IS NULL, request_complete FROM raw_exchanges ORDER BY ordinal",
    ).fetch_all(&mut inspector).await?;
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
        db.bundles("owner", RequestQuery::default()).await?,
        vec![record]
    );
    sqlx::query("UPDATE raw_exchanges SET request_frame = NULL WHERE ordinal = 3")
        .execute(&mut inspector)
        .await?;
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
    let db = Sqlite::open(&path).await?;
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

    let size: i64 =
        sqlx::query_scalar("SELECT length(request_frame) FROM raw_exchanges WHERE ordinal = 0")
            .fetch_one(&mut inspect(&path).await?)
            .await?;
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
fn archive_row(directory: &Path, name: &str) -> mpx_store::Result<Row> {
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
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let mut selected = bundle(
        &scope,
        "selected",
        1,
        vec![Message::text(Role::System, "archived instructions")],
    );
    let thread = ThreadMetadata::new("claude:worker");
    let call = selected.call.as_mut().unwrap();
    call.kind = CallKind::Compaction;
    call.thread = Some(thread.clone());
    call.request.tools.push(transcript_tool());
    selected.attempts[0].event.model = Some("upstream".to_owned());
    selected.attempts[0].event.cost = Some(mpx_store::CostSummary {
        units: Some(42),
        complete: 1,
        ..mpx_store::CostSummary::default()
    });
    let estimate = archive_price_estimate();
    selected.attempts[0].estimate = Some(estimate.clone());
    let diagnostic = mpx_protocol::Diagnostic::builder()
        .stage(mpx_protocol::DiagnosticStage::ClientResponseEncode)
        .kind(mpx_protocol::DiagnosticKind::Dropped)
        .protocol(Protocol::Responses)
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
    let normalized: ModelRequest =
        serde_json::from_str(call.get_string(column(&call, "normalized_request"))?)?;
    assert_eq!(normalized.model, "example");
    assert_eq!(normalized.messages, [] as [Message; 0]);
    assert_eq!(normalized.tools, [transcript_tool()]);
    assert_eq!(call.get_string(column(&call, "call_kind"))?, "compaction");
    assert_eq!(
        serde_json::from_str::<ThreadMetadata>(call.get_string(column(&call, "thread"))?)?,
        thread
    );
    let message = archive_row(archive.path(), "messages.parquet")?;
    assert_eq!(
        serde_json::from_str::<Message>(message.get_string(column(&message, "message"))?)?,
        Message::text(Role::System, "archived instructions")
    );
    assert_eq!(
        call.get_string(column(&call, "input_tip_id"))?,
        message.get_string(column(&message, "message_id"))?
    );
    Ok(())
}

#[tokio::test]
async fn bundle_reads_reject_invalid_request_metadata() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path).await?;
    db.ingest(vec![bundle(&key("owner"), "id", 1, vec![])])
        .await?;
    sqlx::query("UPDATE requests SET payload = jsonb('{}')")
        .execute(&mut inspect(&path).await?)
        .await?;

    assert!(matches!(
        db.bundles("owner", RequestQuery::default()).await,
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
    let db = Sqlite::open(tmp.path().join("shared.sqlite3")).await?;
    let owner = "shared-owner";
    let requests = FILE_WORKERS * usize::try_from(REQUESTS_PER_WORKER).unwrap() + 1;
    assert_eq!(
        db.usage_summary(owner, RequestQuery::default())
            .await?
            .requests,
        requests as u64
    );
    let graph = db.conversation(&key(owner)).await?;
    assert_eq!(graph.transcript.snapshot().calls().len(), requests);
    assert_eq!(graph.transcript.snapshot().nodes().count(), 1);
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
    let db = Sqlite::open(directory.join("shared.sqlite3")).await?;
    let scope = key("shared-owner");
    let messages = vec![Message::text(Role::User, "shared history")];
    let replay = bundle(&scope, "replay", 1, messages.clone());
    for sequence in 2..2 + REQUESTS_PER_WORKER {
        let id = format!("{worker}-{sequence}");
        let entry = bundle(&scope, &id, sequence, messages.clone());
        db.ingest(vec![replay.clone(), entry.clone()]).await?;
        assert_eq!(db.call(&scope, &id).await?, entry.call);
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn sqlite_opens_literal_file_paths() -> mpx_store::Result<()> {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt as _};

    let tmp = tempfile::tempdir()?;
    let path = tmp
        .path()
        .join(OsStr::from_bytes(b"trace%2F?#\xff.sqlite3"));
    let store = Sqlite::open(&path).await?;
    assert!(path.is_file());

    let reader = Sqlite::open_read_only(&path).await?;
    let changes = reader.change_reader().await?;
    let version = changes.data_version().await?;
    let record = bundle(&key("owner"), "record", 1, vec![]);
    store.ingest(vec![record.clone()]).await?;
    assert_ne!(changes.data_version().await?, version);
    assert_eq!(
        reader.bundles("owner", RequestQuery::default()).await?,
        [record]
    );
    assert!(matches!(
        reader.ingest(vec![]).await,
        Err(Error::Invalid("database is read-only"))
    ));
    Ok(())
}

#[tokio::test]
async fn lazy_attempt_scan_keeps_order_and_snapshot_across_pages() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = Sqlite::open(tmp.path().join("trace.sqlite3")).await?;
    let scope = key("owner");
    let mut records = Vec::new();
    for id in ["b", "a"] {
        let mut record = bundle(&scope, id, 1, vec![]);
        record.attempts = (0..300)
            .map(|ordinal| AttemptLog {
                ordinal,
                raw: Some(RawExchange {
                    request: Some(RawBody {
                        bytes: id.as_bytes().to_vec(),
                        complete: true,
                    }),
                    response: None,
                }),
                ..record.attempts[0].clone()
            })
            .collect();
        records.push(record);
    }
    let mut extra = records[0].clone();
    extra.request.request_id = "c".into();
    extra.call = None;
    store.ingest(records).await?;

    let (_, _, rows) = store
        .fold_session_attempt_requests(
            "owner",
            "chat",
            (store.clone(), Some(extra), Vec::new()),
            |(writer, pending, rows), mut capture| {
                Box::pin(async move {
                    if let Some(extra) = pending.take() {
                        writer.ingest(vec![extra]).await?;
                    }
                    let (_, body) = capture.read().await?;
                    assert_eq!(body.bytes, capture.request_id.as_bytes());
                    rows.push((capture.request_id.to_owned(), capture.ordinal));
                    Ok(())
                })
            },
        )
        .await?;
    let expected: Vec<_> = ["a", "b"]
        .into_iter()
        .flat_map(|id| (0..300).map(move |ordinal| (id.to_owned(), ordinal)))
        .collect();
    assert_eq!(rows, expected);
    assert!(store.request("owner", "c").await?.is_some());
    Ok(())
}

#[cfg(feature = "parquet")]
#[tokio::test]
async fn parquet_export_pages_through_unscoped_and_scoped_requests() -> mpx_store::Result<()> {
    use std::collections::BTreeSet;

    let store = Sqlite::memory().await?;
    let archive = tempfile::tempdir()?;
    let mut expected = BTreeSet::new();
    let mut records = Vec::new();
    for owner in ["first", "second"] {
        let scope = key(owner);
        for sequence in 0..300 {
            let id = format!("request-{sequence}");
            let mut record = bundle(&scope, &id, sequence, vec![]);
            record.call = None;
            if sequence < 150 {
                record.request.conversation = None;
            }
            expected.insert((owner.to_owned(), id));
            records.push(record);
        }
    }
    store.ingest(records).await?;
    store.export_parquet(archive.path()).await?;
    let reader = SerializedFileReader::new(std::fs::File::open(
        archive.path().join("requests.parquet"),
    )?)?;
    let mut count = 0;
    for row in reader.get_row_iter(None)? {
        let row = row?;
        let owner = row.get_string(column(&row, "owner"))?;
        let id = row.get_string(column(&row, "request_id"))?;
        assert!(expected.remove(&(owner.clone(), id.clone())));
        count += 1;
    }
    assert_eq!(count, 600);
    assert!(expected.is_empty());
    Ok(())
}
