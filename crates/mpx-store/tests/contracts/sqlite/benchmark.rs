//! Reproducible file-backed workloads for comparing archive layouts.
use super::{bundle, key, transcript_tool};
use mpx_protocol::{Message, Role};
use mpx_store::{BodyPart, RawBody, RawExchange, RequestQuery, Sqlite, StoreBackend};
use std::time::Instant;

#[tokio::test]
#[ignore = "manual release storage and lookup benchmark"]
async fn archive_workloads() -> mpx_store::Result<()> {
    let dir = tempfile::tempdir()?;
    let scope = key("bench");
    let file = dir.path().join("metadata.db");
    let store = Sqlite::open(&file).await?;
    let reader = Sqlite::open_read_only(&file).await?;
    let mut timings = Vec::new();
    let mut index = 0;
    for n in [10_000, 100_000] {
        let begin = Instant::now();
        while index < n {
            let end = (index + 128).min(n);
            let rows = (index..end)
                .map(|i| {
                    let mut k = scope.clone();
                    k.conversation = format!("session-{}", i / 100);
                    let mut b = bundle(&k, &i.to_string(), i, vec![]);
                    b.call = None;
                    b
                })
                .collect();
            let t = Instant::now();
            store.ingest(rows).await?;
            timings.push(t.elapsed());
            index = end;
        }
        let write = begin.elapsed();
        timings.sort();
        let t = Instant::now();
        for _ in 0..10 {
            std::hint::black_box(
                reader
                    .request_summaries("bench", RequestQuery::default())
                    .await?,
            );
        }
        let lookup = t.elapsed() / 10;
        let t = Instant::now();
        std::hint::black_box(reader.session_summaries("bench", None, 20).await?);
        let sessions = t.elapsed();
        let wal = store.storage_stats().await?.wal_bytes;
        store.compact().await?;
        eprintln!(
            "requests={n} write={write:?} batch_p50={:?} batch_p95={:?} lookup={lookup:?} sessions={sessions:?} wal={wal} db={}",
            timings[timings.len() / 2],
            timings[timings.len() * 95 / 100],
            store.storage_stats().await?.database_bytes
        );
    }
    let store = Sqlite::open(dir.path().join("history.db")).await?;
    let mut history = Vec::new();
    let mut batch = Vec::new();
    for i in 1..=2000 {
        history.push(Message::text(Role::User, format!("step {i}")));
        let mut b = bundle(&scope, &i.to_string(), i, history.clone());
        b.call.as_mut().unwrap().request.tools = vec![transcript_tool()];
        batch.push(b);
        if i % 20 == 0 {
            store.ingest(std::mem::take(&mut batch)).await?;
        }
        if [100, 500, 1000, 2000].contains(&i) {
            let start = Instant::now();
            let call = store.call(&scope, &i.to_string()).await?.unwrap();
            assert_eq!(call.request.messages.len(), history.len());
            let last = start.elapsed();
            let start = Instant::now();
            let graph = store.conversation(&scope).await?;
            let load = start.elapsed();
            assert_eq!(graph.transcript.nodes().len(), history.len());
            store.compact().await?;
            eprintln!(
                "history={i} last={last:?} session={load:?} db={}",
                store.storage_stats().await?.database_bytes
            );
        }
    }
    let t = Instant::now();
    while store.prune("bench", 3000, 512).await? > 0 {}
    store.checkpoint().await?;
    eprintln!("history prune={:?}", t.elapsed());
    Ok(())
}

#[tokio::test]
#[ignore = "manual release retry and body size benchmark"]
async fn body_workloads() -> mpx_store::Result<()> {
    for (attempts, size) in [
        (1, 1024),
        (10, 65536),
        (100, 65536),
        (1, 1 << 20),
        (1, 8 << 20),
    ] {
        let dir = tempfile::tempdir()?;
        let store = Sqlite::open(dir.path().join("body.db")).await?;
        let mut b = bundle(&key("bench"), "r", 1, vec![]);
        let raw = RawExchange {
            request: Some(RawBody {
                bytes: vec![b'x'; size],
                complete: true,
            }),
            response: None,
        };
        b.request.raw = Some(raw.clone());
        let mut attempt = b.attempts.remove(0);
        attempt.raw = Some(raw);
        for i in 0..attempts {
            attempt.ordinal = i;
            b.attempts.push(attempt.clone());
        }
        let t = Instant::now();
        store.ingest(vec![b]).await?;
        let write = t.elapsed();
        let t = Instant::now();
        for _ in 0..10 {
            let body = store
                .exchange_body("bench", "r", Some(attempts - 1), BodyPart::Request)
                .await?
                .unwrap();
            assert_eq!(body.bytes.len(), size);
        }
        let read = t.elapsed() / 10;
        store.compact().await?;
        eprintln!(
            "size={size} attempts={attempts} write={write:?} read={read:?} db={}",
            store.storage_stats().await?.database_bytes
        );
    }
    Ok(())
}

#[tokio::test]
#[ignore = "manual release duplicate payload benchmark"]
async fn shared_payloads() -> mpx_store::Result<()> {
    for unique in [100, 50, 10, 1] {
        let dir = tempfile::tempdir()?;
        let store = Sqlite::open(dir.path().join("shared.db")).await?;
        let scope = key("bench");
        let rows = (0_u64..100)
            .map(|index| {
                let mut b = bundle(&scope, &index.to_string(), index, vec![]);
                b.call = None;
                b.request.raw = Some(RawExchange {
                    request: Some(RawBody {
                        bytes: (index % unique).to_le_bytes().repeat(8192),
                        complete: true,
                    }),
                    response: None,
                });
                b
            })
            .collect();
        let start = Instant::now();
        store.ingest(rows).await?;
        let write = start.elapsed();
        let stats = store.storage_stats().await?;
        assert_eq!(stats.blob_count, unique);
        let start = Instant::now();
        store.verify().await?;
        eprintln!(
            "unique={unique}/100 write={write:?} verify={:?} stored={}",
            start.elapsed(),
            stats.blob_stored_bytes
        );
    }
    Ok(())
}
