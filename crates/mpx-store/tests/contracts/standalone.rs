//! Applications can capture calls without the HTTP gateway.
use mpx_graph::{CallKind, CallOutcome, CallRecord};
use mpx_model::{ApiError, ApiErrorKind, Message, ModelRequest, ModelResponse, Protocol};
use mpx_store::{
    AttemptLog, Bundle, ConversationKey, Error, Outcome, RequestCompletion, RequestLog, Result,
};

#[test]
fn normalized_call_uses_explicit_scope_and_observed_facts() -> Result<()> {
    let key = ConversationKey::new("owner", "authorized")?;
    let mut request = ModelRequest::new("requested", [Message::user("hello")]);
    request.session_id = Some("client".into());
    request.stream = true;
    request.protocol = Some(Protocol::Messages);
    let mut response = ModelResponse::text("hello");
    response.model = "served".into();
    response.usage.output_tokens = Some(3);
    response.service_tier = Some("priority".into());
    let mut call = CallRecord::new("request", 1, request, response);
    call.kind = CallKind::Auxiliary;
    call.user_agent = Some("test".into());
    call.links.trace = mpx_store::TraceContext::from_traceparent(
        "00-0123456789abcdef0123456789abcdef-1234567890abcdef-01",
    );
    let bundle = Bundle::from_call(key.clone(), call.clone(), 10, 55)?;
    let log = &bundle.request;
    assert_eq!(log.owner, "owner");
    assert_eq!(log.conversation.as_ref(), Some(&key));
    assert_eq!(log.request_id, call.id);
    assert_eq!(log.call_kind, Some(CallKind::Auxiliary));
    assert_eq!(log.event.duration_ns, 45);
    assert_eq!(log.event.model.as_deref(), Some("requested"));
    assert_eq!(log.event.response_model.as_deref(), Some("served"));
    assert_eq!(log.event.service_tier.as_deref(), Some("priority"));
    assert_eq!(log.event.usage.output_tokens, Some(3));
    assert_eq!(log.event.protocol.as_deref(), Some("messages"));
    assert_eq!(log.event.operation.as_deref(), Some("generate"));
    assert_eq!(log.event.http.user_agent, call.user_agent);
    assert_eq!(log.event.trace, call.links.trace);
    assert!(log.event.streaming);
    assert_eq!(log.event.stream_end, None);
    assert_eq!(log.event.outcome, Outcome::Complete);
    assert_eq!(bundle.call, Some(call));
    assert_eq!(bundle.attempts, []);
    Ok(())
}

#[test]
fn errors_and_interrupted_calls_keep_distinct_outcomes() -> Result<()> {
    let key = ConversationKey::new("owner", "session")?;
    let error = ApiError::new(ApiErrorKind::Timeout, "timed out");
    let call = CallRecord::new("one", 1, ModelRequest::default(), error.clone());
    let log = Bundle::from_call(key.clone(), call, 50, 49)?.request;
    assert_eq!(log.event.outcome, Outcome::Error);
    assert_eq!(log.event.error.as_deref(), Some("timeout"));
    assert_eq!(log.event.duration_ns, 0);

    let mut partial = ModelResponse::text("in progress");
    partial.usage.input_tokens = Some(12);
    let mut call = CallRecord::new(
        "two",
        2,
        ModelRequest::default(),
        CallOutcome::Interrupted {
            partial: Some(partial),
            error: Some(error),
        },
    );
    let log = Bundle::from_call(key.clone(), call.clone(), 1, 2)?.request;
    assert_eq!(log.event.outcome, Outcome::Interrupted);
    assert_eq!(log.event.error.as_deref(), Some("timeout"));
    assert_eq!(log.event.usage.input_tokens, Some(12));
    assert!(ConversationKey::new("", "session").is_err());
    assert!(ConversationKey::new("owner", "s".repeat(1025)).is_err());
    call.id.clear();
    assert!(Bundle::from_call(key, call, 1, 2).is_err());
    let log = RequestLog::new(
        "owner",
        "id",
        RequestCompletion::new(1, 2, Outcome::Complete),
    );
    Bundle::new(log).validate()
}

#[test]
fn bundle_attempt_limit_is_inclusive() -> Result<()> {
    let event = RequestCompletion::new(1, 2, Outcome::Complete);
    let attempt = AttemptLog {
        ordinal: 0,
        estimate: None,
        event: event.clone(),
        sent_tier: None,
        cache_write_hint: mpx_model::CacheWriteHint::default(),
        usage_incomplete: false,
        raw: None,
        raw_omission: None,
    };
    let mut bundle = Bundle::new(RequestLog::new("owner", "limited", event));
    bundle.attempts = (0..=1023)
        .map(|ordinal| AttemptLog {
            ordinal,
            ..attempt.clone()
        })
        .collect();
    bundle.validate()?;

    bundle.attempts.push(AttemptLog {
        ordinal: 1024,
        ..attempt
    });
    assert!(matches!(
        bundle.validate(),
        Err(Error::Limit("attempts per request"))
    ));
    Ok(())
}

#[cfg(feature = "recorder")]
#[tokio::test]
async fn recorder_accepts_a_batch_writer_and_continues_after_a_failed_batch() -> Result<()> {
    use mpx_store::{Recorder, RecorderConfig, RecorderStats};
    let config = RecorderConfig {
        batch_bundles: 1,
        ..RecorderConfig::default()
    };
    let (sender, receiver) = std::sync::mpsc::channel();
    let recorder = Recorder::with_sink(
        move |mut batch| {
            assert_eq!(batch.len(), 1);
            let bundle = batch.pop().unwrap();
            bundle.validate()?;
            let id = bundle.request.request_id;
            if id == "fail" {
                return Err(Error::Conflict(id));
            }
            sender.send(id).unwrap();
            Ok(())
        },
        config,
    )?;
    let record = |id: &str| {
        let log = RequestLog::new("owner", id, RequestCompletion::new(1, 2, Outcome::Complete));
        recorder.try_record(Bundle::new(log))
    };
    for id in ["first", "fail", "last"] {
        assert!(record(id));
    }
    let copy = recorder.clone();
    let (first, second) = tokio::join!(recorder.shutdown(), copy.shutdown());
    assert_eq!(first, second);
    assert_eq!(first, recorder.shutdown().await);
    assert_eq!(
        first,
        RecorderStats {
            committed: 2,
            failed: 1,
            dropped: 0
        }
    );
    assert_eq!(receiver.try_iter().collect::<Vec<_>>(), ["first", "last"]);
    assert!(!record("closed"));
    assert_eq!(recorder.stats().dropped, 1);
    Ok(())
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn shared_catalogs_and_copy_on_write_edits_keep_exact_json() -> Result<()> {
    use mpx_model::{Tool, ToolCatalog};
    use mpx_store::{Sqlite, StoreBackend};
    let store = Sqlite::memory().await?;
    let key = ConversationKey::new("owner", "catalogs")?;
    let mut tools = ToolCatalog::from([Tool::function("search", "find", serde_json::json!({}))]);
    tools[0]
        .extensions_mut()
        .insert_wire_field(Protocol::Messages, "value", 0.0);
    let mut edited = tools.clone();
    edited[0]
        .extensions_mut()
        .insert_wire_field(Protocol::Messages, "value", -0.0);
    // Value equality alone would incorrectly reuse the previous blob.
    assert_eq!(tools, edited);
    let catalogs = [tools.clone(), tools, edited, ToolCatalog::default()];
    let mut bundles = Vec::new();
    for (i, catalog) in catalogs.iter().enumerate() {
        let mut request = ModelRequest::new("test", [Message::user("question")]);
        request.tools = catalog.clone();
        let call = CallRecord::new(i.to_string(), i as u64, request, ModelResponse::text("ok"));
        bundles.push(Bundle::from_call(key.clone(), call, 1, 2)?);
    }
    store.ingest(bundles).await?;
    let graph = store.conversation(&key).await?.transcript;
    assert_eq!(graph.call_paths().len(), catalogs.len());
    for (path, expected) in graph.call_paths().zip(catalogs) {
        assert_eq!(
            serde_json::to_vec(&path.envelope.request.tools)?,
            serde_json::to_vec(&expected)?
        );
    }
    store.verify().await?;
    Ok(())
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn standalone_sqlite_keeps_the_full_call_and_its_authorized_scope() -> Result<()> {
    use mpx_graph::{CallLinks, ThreadMetadata};
    use mpx_model::{Extensions, Tool};
    use mpx_store::{Sqlite, StoreBackend};
    let store = Sqlite::memory().await?;
    let key = ConversationKey::new("owner", "session")?;
    let mut request = ModelRequest::new("test", [Message::user("question")]);
    request.tools = [Tool::function(
        "search",
        "doc".repeat(65536),
        serde_json::json!({"type":"object"}),
    )]
    .into();
    let mut call = CallRecord::new("id", 1, request, ModelResponse::text("large".repeat(65536)));
    call.links = CallLinks::builder()
        .request_id("provider-id")
        .turn_id("turn-id")
        .build();
    call.thread = Some(ThreadMetadata::new("thread"));
    call.agent = Some("custom".into());
    call.user_agent = Some("client".into());
    call.extensions = Extensions::new().with_wire_field(Protocol::Messages, "custom", 42);
    let bundle = Bundle::from_call(key.clone(), call.clone(), 10, 12)?;
    store.ingest(vec![bundle.clone()]).await?;
    store.ingest(vec![bundle]).await?;
    assert_eq!(store.call(&key, "id").await?, Some(call));
    assert!(
        store
            .call(&ConversationKey::new("other", "session")?, "id")
            .await?
            .is_none()
    );
    let conversation = store.conversation(&key).await?;
    assert_eq!(
        conversation
            .transcript
            .main_or_latest()
            .unwrap()
            .messages()
            .len(),
        2
    );
    store.restore(conversation).await?;
    store.verify().await?;
    Ok(())
}
