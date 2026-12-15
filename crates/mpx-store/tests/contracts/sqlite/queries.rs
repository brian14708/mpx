//! SQLite query, summary, pagination, and trace export contracts.

use mpx_graph::CallKind;
use mpx_store::{
    ConversationKey, Cursor, Error, Outcome, RequestQuery, Sqlite, StoreBackend, TraceContext,
    UsageSummary,
};

use super::{bundle, key};

#[tokio::test]
async fn conversation_call_timestamps_include_only_matching_calls() -> mpx_store::Result<()> {
    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let mut captured = bundle(&scope, "captured", 1, vec![]);
    captured.request.event.observed_at = i64::MAX.cast_unsigned();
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
        vec![("captured".to_owned(), i64::MAX.cast_unsigned())]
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
async fn restored_sessions_are_searchable_and_ordered_without_creating_logs()
-> mpx_store::Result<()> {
    use mpx_graph::{CallMetrics, CallOutcome, MessageGraph};
    use mpx_store::Conversation;

    let db = Sqlite::memory().await?;
    let scope = key("owner");
    let mut record = bundle(&scope, "standalone", 1, vec![]).call.unwrap();
    record.request.model = "restored-model".into();
    record.user_agent = Some("restored-agent".into());
    record.outcome = CallOutcome::interrupted(None);
    let mut title = bundle(&scope, "title", 2, vec![]).call.unwrap();
    title.kind = CallKind::Auxiliary;
    let transcript = MessageGraph::from_calls(&scope.conversation, [record, title.clone()])?
        .with_call_metrics(
            [(
                "standalone".into(),
                CallMetrics::builder().started_at_ns(20).build(),
            )]
            .into(),
        );
    let snapshot = Conversation {
        key: scope.clone(),
        transcript,
    };
    db.restore(snapshot.clone()).await?;
    db.restore(snapshot).await?;
    db.restore(Conversation {
        key: ConversationKey::new("owner", "titles")?,
        transcript: MessageGraph::from_calls("titles", [title])?,
    })
    .await?;
    let live = ConversationKey::new("owner", "log")?;
    db.ingest(vec![bundle(&live, "live", 10, vec![])]).await?;

    let summary = db
        .session_summary("owner", &scope.conversation)
        .await?
        .unwrap();
    assert_eq!(summary.started_at, 20);
    assert_eq!(summary.requests, 0);
    assert_eq!(summary.model.as_deref(), Some("restored-model"));
    assert_eq!(summary.user_agent.as_deref(), Some("restored-agent"));
    assert_eq!(
        db.session_summaries("owner", None, 1).await?,
        std::slice::from_ref(&summary)
    );
    assert_eq!(
        db.search_sessions("owner", &scope.conversation, None, 5, false)
            .await?,
        std::slice::from_ref(&summary)
    );
    assert_eq!(db.session_summaries("other", None, 10).await?, []);
    let page = db
        .session_summaries("owner", Some((20, summary.id.clone())), 10)
        .await?;
    assert_eq!(page.len(), 1);
    assert_eq!(page[0].id, "log");
    assert_eq!(db.conversations("owner", None, 10).await?[0].started_at, 20);
    assert!(db.request("owner", "standalone").await?.is_none());

    // Removing the last gateway log leaves the original restored session.
    db.ingest(vec![bundle(&scope, "later", 30, vec![])]).await?;
    assert_eq!(
        db.session_summaries("owner", None, 1).await?[0].started_at,
        30
    );
    assert_eq!(db.prune("owner", 31, 10).await?, 2);
    assert_eq!(db.session_summaries("owner", None, 5).await?, [summary]);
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
            parent_span_id: None,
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
    assert_eq!(db.conversation_call_timestamps(&scope).await?, vec![]);
    assert_eq!(
        db.session_conversation("owner", &scope.conversation)
            .await?,
        None
    );
    assert_eq!(
        db.bundles("owner", RequestQuery::default()).await?,
        vec![observed]
    );
    assert_eq!(db.prune("owner", 2, 100).await?, 1);
    assert_eq!(db.call(&scope, "shared").await?, previous.call);
    Ok(())
}
