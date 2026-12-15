//! SQLite persistence and backend contracts.

mod concurrency;
mod queries;
mod raw;
mod storage;

use std::path::Path;

use mpx_graph::{CallOutcome, CallRecord, MessageGraph};
use mpx_model::{Block, Message, ModelRequest, ModelResponse, Role, Tool};
use mpx_store::{
    AttemptLog, Bundle, ConversationKey, Cursor, Error, Outcome, RawBody, RawExchange,
    RequestCompletion, RequestLog, RequestQuery, Sqlite, StoreBackend,
};
use sqlx::{
    ConnectOptions as _,
    sqlite::{SqliteConnectOptions, SqliteConnection},
};

async fn inspect(path: &Path) -> mpx_store::Result<SqliteConnection> {
    Ok(SqliteConnectOptions::new().filename(path).connect().await?)
}

fn key(owner: &str) -> ConversationKey {
    ConversationKey::new(owner, "chat").unwrap()
}

fn bundle(scope: &ConversationKey, id: &str, sequence: u64, messages: Vec<Message>) -> Bundle {
    let mut event = RequestCompletion::new(sequence, sequence + 1, Outcome::Complete);
    event.protocol = Some("responses".into());
    event.operation = Some("generate".into());
    event.model = Some("example".into());
    event.http.status = Some(200);
    let call = CallRecord::new(
        id,
        sequence,
        ModelRequest::new("example", messages),
        ModelResponse::builder()
            .id(format!("resp-{id}"))
            .model("example")
            .content([Block::text("ok")])
            .build(),
    );
    let mut request = RequestLog::new(&scope.owner, id, event.clone());
    request.call_kind = Some(call.kind);
    request.conversation = Some(scope.clone());
    Bundle {
        request,
        attempts: vec![AttemptLog {
            ordinal: 0,
            estimate: None,
            event,
            sent_tier: None,
            cache_write_hint: mpx_model::CacheWriteHint::default(),
            usage_incomplete: false,
            raw: None,
            raw_omission: None,
        }],
        call: Some(call),
    }
}

fn transcript_tool() -> Tool {
    Tool::function(
        "lookup",
        "Find data",
        serde_json::json!({"type":"object", "properties":{"query":{"type":"string"}}}),
    )
}

#[tokio::test]
async fn scored_transcripts_round_trip_through_store() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let mut complete = bundle(&scope, "complete", 1, vec![]);
    let mut interrupted = bundle(&scope, "interrupted", 2, vec![]);
    let complete_call = complete.call.as_mut().unwrap();
    complete_call.request.sampling.temperature = Some(0.999_396_034_805_241_1);
    let CallOutcome::Complete { response, .. } = &complete_call.outcome else {
        unreachable!()
    };
    interrupted.call.as_mut().unwrap().outcome = CallOutcome::Interrupted {
        partial: Some(response.clone()),
        error: None,
    };
    db.ingest(vec![complete.clone(), interrupted.clone()])
        .await?;
    assert_eq!(db.call(&scope, "complete").await?, complete.call);
    let snapshot = MessageGraph::from_calls(
        &scope.conversation,
        [
            complete.call.clone().unwrap(),
            interrupted.call.clone().unwrap(),
        ],
    )?;
    assert_eq!(db.conversation(&scope).await?.transcript, snapshot);

    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    assert_eq!(bundles, vec![interrupted, complete]);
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
    assert_eq!(graph.transcript.nodes().count(), 3);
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
    let selected = graph.transcript.thread("b").unwrap();
    assert_eq!(selected.messages().len(), 4);
    assert_eq!(
        selected
            .calls()
            .iter()
            .map(|call| call.id())
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    let bundles = db.bundles("owner", RequestQuery::default()).await?;
    assert_eq!(bundles, vec![second, first]);
    assert_eq!(db.conversations("owner", None, 10).await?[0].started_at, 2);
    assert_eq!(db.prune("owner", 2, 100).await?, 1);
    db.checkpoint().await?;
    assert_eq!(db.conversation(&scope).await?.transcript.nodes().count(), 3);
    assert_eq!(db.prune("owner", 3, 100).await?, 1);
    db.checkpoint().await?;
    assert!(
        db.conversation(&scope)
            .await?
            .transcript
            .nodes()
            .next()
            .is_none()
    );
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

#[cfg(feature = "recorder")]
#[tokio::test]
async fn recorder_shutdown_drains_partial_batch() -> mpx_store::Result<()> {
    use mpx_store::{Recorder, RecorderConfig};

    let db = Sqlite::memory().await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
    assert!(recorder.try_record(bundle(&key("owner"), "req", 1, Vec::new())));
    assert_eq!(recorder.shutdown().await.committed, 1);
    assert!(db.request("owner", "req").await?.is_some());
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
    sqlx::query("UPDATE calls SET message_count=2")
        .execute(&mut inspect(&path).await?)
        .await?;

    assert!(matches!(
        db.call(&scope, "saved").await,
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        db.conversation(&scope).await,
        Err(Error::Invalid(_))
    ));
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
              + (SELECT count(*) FROM messages)
              + (SELECT count(*) FROM attempts) - 1",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(remaining, 0);
    Ok(())
}

#[tokio::test]
async fn bundle_reads_reject_invalid_request_metadata() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path).await?;
    db.ingest(vec![bundle(&key("owner"), "id", 1, vec![])])
        .await?;
    sqlx::query("UPDATE requests SET metadata = jsonb_remove(metadata, '$.event.streaming')")
        .execute(&mut inspect(&path).await?)
        .await?;

    assert!(matches!(
        db.bundles("owner", RequestQuery::default()).await,
        Err(Error::Json(_))
    ));
    Ok(())
}
