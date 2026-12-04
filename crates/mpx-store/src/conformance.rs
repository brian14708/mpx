//! Backend contract checks for a disposable, empty store.

use mpx_protocol::{Message, ModelRequest, Role};

use crate::{
    Bundle, CallOutcome, CallRecord, ConversationKey, Error, Event, Outcome, ReadLimits,
    RequestLog, RequestQuery, Result, StoreBackend,
};

/// Exercise atomicity, idempotence, scoped reads, compaction, and pruning.
///
/// Supply an empty backend backed by disposable data. Run engine-specific
/// durability and transaction-failure tests alongside this contract.
///
/// # Errors
/// Returns a store error or identifies a violated contract.
pub async fn check(backend: &dyn StoreBackend) -> Result<()> {
    let limits = ReadLimits::default();
    let key = ConversationKey {
        owner: "conformance".into(),
        conversation: "chat".into(),
    };
    let hello = Message::text(Role::User, "hello");
    let first = bundle(&key, "one", 1, vec![hello.clone()]);
    let second = bundle(
        &key,
        "two",
        2,
        vec![hello, Message::text(Role::User, "again")],
    );
    backend.ingest(vec![first.clone(), second.clone()]).await?;
    backend.ingest(vec![first.clone()]).await?;
    let exact = backend.call(&key, "two", limits).await?;
    let graph = backend.conversation(&key, limits).await?;
    if exact != second.call || graph.nodes.len() != 2 {
        return Err(Error::Invalid("conformance: exact shared history"));
    }
    let mut conflict = first.clone();
    conflict.request.event.streaming = true;
    let third = bundle(&key, "three", 3, Vec::new());
    if !matches!(
        backend.ingest(vec![third, conflict]).await,
        Err(Error::Conflict(_))
    ) {
        return Err(Error::Invalid("conformance: conflict detection"));
    }
    let logs = backend
        .requests(&key.owner, RequestQuery::default())
        .await?;
    if logs != [second.request, first.request]
        || backend.request("unrelated", "two").await?.is_some()
    {
        return Err(Error::Invalid("conformance: atomic scoped queries"));
    }
    if backend.prune(&key.owner, 2, 1).await? != 1
        || backend.call(&key, "one", limits).await?.is_some()
        || backend.call(&key, "two", limits).await? != exact
    {
        return Err(Error::Invalid("conformance: pruning shared paths"));
    }
    backend.delete_conversation(&key).await?;
    if backend.request(&key.owner, "two").await?.is_some() {
        return Err(Error::Invalid("conformance: scoped deletion"));
    }
    Ok(())
}

fn bundle(key: &ConversationKey, id: &str, sequence: u64, messages: Vec<Message>) -> Bundle {
    Bundle {
        request: RequestLog {
            owner: key.owner.clone(),
            request_id: id.to_owned(),
            conversation: Some(key.clone()),
            event: Event {
                started_at: sequence,
                observed_at: sequence + 1,
                duration_ns: 1,
                time_to_first_token_ns: None,
                time_per_output_token_ns: None,
                protocol: Some("chat_completions".into()),
                operation: Some("generate".into()),
                provider: None,
                model: Some("test".into()),
                response_model: None,
                service_tier: None,
                http: crate::HttpMetadata::default(),
                outcome: Outcome::Interrupted,
                error: None,
                streaming: false,
                usage: mpx_protocol::Usage::default(),
                cost: None,
                trace: None,
                attributes: std::collections::BTreeMap::new(),
                source: None,
            },
            diagnostics: Vec::new(),
            transcript_omission: None,
            raw: None,
            raw_omission: None,
        },
        attempts: Vec::new(),
        call: Some(
            CallRecord::builder()
                .id(id)
                .sequence(sequence)
                .request(
                    ModelRequest::builder()
                        .model("test")
                        .messages(messages)
                        .build(),
                )
                .outcome(CallOutcome::Interrupted {
                    partial: None,
                    error: None,
                })
                .build(),
        ),
    }
}
