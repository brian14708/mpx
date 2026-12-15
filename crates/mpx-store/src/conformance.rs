//! Backend contract checks for a disposable, empty store.

use mpx_graph::{CallMetrics, CallOutcome, CallRecord};
use mpx_model::{Block, ImageBlock, MediaSource, Message, ModelRequest, Protocol, Role};

use crate::{Bundle, ConversationKey, Error, RequestQuery, Result, StoreBackend};

/// Exercise atomicity, idempotence, scoped reads, pruning, snapshot restore
/// and retention of referenced uploads.
///
/// Supply an empty backend backed by disposable data. Run engine-specific
/// durability and transaction-failure tests alongside this contract.
///
/// # Errors
/// Returns a store error or identifies a violated contract.
pub async fn check(backend: &impl StoreBackend) -> Result<()> {
    let key = ConversationKey::new("conformance", "chat")?;
    let payload = b"sample image";
    let upload = backend
        .put_blob(&key.owner, payload, "image/png", None)
        .await?;
    let digest = upload
        .digest
        .clone()
        .ok_or(Error::Invalid("conformance: upload digest"))?;
    let image = Block::Image(ImageBlock::new(MediaSource::blob(upload)));
    let hello = Message::new(Role::User, [Block::text("hello"), image]);
    let first = bundle(&key, "one", 1, vec![hello.clone()])?;
    let second = bundle(&key, "two", 2, vec![hello, Message::user("again")])?;
    backend.ingest(vec![first.clone(), second.clone()]).await?;
    backend.ingest(vec![first.clone()]).await?;
    let exact = backend.call(&key, "two").await?;
    let mut graph = backend.conversation(&key).await?;
    if exact != second.call || graph.transcript.nodes().count() != 2 {
        return Err(Error::Invalid("conformance: exact shared history"));
    }
    let mut conflict = first.clone();
    conflict.request.event.streaming = true;
    let third = bundle(&key, "three", 3, Vec::new())?;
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
        || backend.call(&key, "one").await?.is_some()
        || backend.call(&key, "two").await? != exact
    {
        return Err(Error::Invalid("conformance: pruning shared paths"));
    }
    backend.delete_conversation(&key).await?;
    if backend.request(&key.owner, "two").await?.is_some() {
        return Err(Error::Invalid("conformance: scoped deletion"));
    }
    // Supply evidence independently of what this backend derives from its logs.
    // Otherwise a backend that always returns an empty metrics map could pass.
    let mut metrics = graph.transcript.call_metrics().clone();
    metrics.insert(
        "one".into(),
        CallMetrics::builder()
            .cost_usd(0.25)
            .started_at_ns(1)
            .build(),
    );
    graph.transcript = graph.transcript.with_call_metrics(metrics);
    backend.restore(graph.clone()).await?;
    backend.restore(graph.clone()).await?;
    let restored = backend.conversation(&key).await?;
    if restored != graph
        || restored.transcript.call_metrics() != graph.transcript.call_metrics()
        || backend.request(&key.owner, "two").await?.is_some()
    {
        return Err(Error::Invalid(
            "conformance: snapshot measurements without request logs",
        ));
    }
    if !backend.release_blob(&key.owner, &digest).await?
        || !backend.has_blob(&key.owner, &digest).await?
        || backend.get_blob(&key.owner, &digest).await?.as_deref() != Some(payload.as_slice())
        || backend.has_blob("unrelated", &digest).await?
    {
        return Err(Error::Invalid("conformance: scoped media retention"));
    }
    backend.delete_conversation(&key).await?;
    if backend.has_blob(&key.owner, &digest).await? {
        return Err(Error::Invalid("conformance: unreferenced upload"));
    }
    Ok(())
}

fn bundle(
    key: &ConversationKey,
    id: &str,
    sequence: u64,
    messages: Vec<Message>,
) -> Result<Bundle> {
    let mut request = ModelRequest::new("test", messages);
    request.protocol = Some(Protocol::ChatCompletions);
    let call = CallRecord::new(id, sequence, request, CallOutcome::interrupted(None));
    Bundle::from_call(key.clone(), call, sequence, sequence + 1)
}

#[cfg(all(test, feature = "sqlite"))]
mod tests {
    use super::check;
    use crate::{Result, Sqlite};

    #[tokio::test]
    async fn sqlite_conforms_to_backend_contract() -> Result<()> {
        check(&Sqlite::memory().await?).await
    }
}
