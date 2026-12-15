//! SQLite raw HTTP body compression, deduplication, and lazy attempt scan contracts.

use mpx_store::{
    AttemptLog, BodyPart, Error, RawBody, RawExchange, RequestQuery, Sqlite, StoreBackend,
};
use sha2::{Digest as _, Sha256};

use super::{bundle, inspect, key};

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

    let mut changed_body = record.clone();
    changed_body
        .request
        .raw
        .as_mut()
        .unwrap()
        .response
        .as_mut()
        .unwrap()
        .complete = false;
    assert!(matches!(
        db.ingest(vec![changed_body]).await,
        Err(Error::Conflict(_))
    ));

    let mut inspector = inspect(&path).await?;
    let codecs: (String, String) = sqlx::query_as(
        "SELECT x.compression,y.compression FROM requests r
         JOIN request_chunks c ON c.request_id=r.id AND c.attempt=-1
         JOIN blobs x ON x.id=c.blob_id JOIN blobs y ON y.id=r.response_blob_id",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(codecs, ("zstd".into(), "none".into()));
    let reopened = Sqlite::open(&path).await?;
    assert_eq!(
        reopened.request("owner", "id").await?.unwrap(),
        (record.request.clone(), record.attempts.clone())
    );
    assert_eq!(
        reopened.bundles("owner", RequestQuery::default()).await?,
        vec![record]
    );
    sqlx::query("UPDATE blobs SET data = x'ff' WHERE id IN (SELECT blob_id FROM request_chunks WHERE attempt=-1)")
        .execute(&mut inspector)
        .await?;
    assert!(matches!(
        db.request("owner", "id").await,
        Err(Error::Invalid("invalid blob encoding or size"))
    ));
    Ok(())
}

#[tokio::test]
async fn repeated_raw_requests_share_content_across_retries() -> mpx_store::Result<()> {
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
    let count: i64 =
        sqlx::query_scalar("SELECT count(DISTINCT blob_id) FROM request_chunks WHERE attempt>=0")
            .fetch_one(&mut inspector)
            .await?;
    assert_eq!(count, 3);
    assert_eq!(
        db.request("owner", "id").await?,
        Some((record.request.clone(), record.attempts.clone())),
    );
    assert_eq!(
        db.bundles("owner", RequestQuery::default()).await?,
        vec![record]
    );
    assert!(
        sqlx::query("UPDATE attempts SET chunks_sha256 = NULL WHERE ordinal = 3")
            .execute(&mut inspector)
            .await
            .is_err()
    );
    Ok(())
}

#[tokio::test]
async fn upstream_requests_are_independently_decodable() -> mpx_store::Result<()> {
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
        sqlx::query_scalar("SELECT length(data) FROM blobs WHERE id=(SELECT blob_id FROM request_chunks WHERE attempt=0)")
            .fetch_one(&mut inspect(&path).await?)
            .await?;
    assert_eq!(usize::try_from(size).unwrap(), upstream.len());
    let retry = db.request_exchange("owner", "id", Some(1)).await?.unwrap();
    assert_eq!(retry.raw, record.attempts[1].raw);
    assert_eq!(
        db.exchange_body("owner", "id", Some(1), BodyPart::Request)
            .await?,
        retry.raw.unwrap().request
    );
    assert!(
        db.exchange_body("other", "id", Some(1), BodyPart::Request)
            .await?
            .is_none()
    );
    assert!(
        db.exchange_body("owner", "id", Some(1), BodyPart::Response)
            .await?
            .is_none()
    );
    assert_eq!(
        db.request("owner", "id").await?,
        Some((record.request, record.attempts))
    );
    Ok(())
}

#[tokio::test]
async fn shifted_histories_share_chunks_and_survive_pruning() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("history.sqlite3");
    let db = Sqlite::open(&path).await?;
    let scope = key("owner");
    let history = (0_u32..8192)
        .flat_map(|seed| Sha256::digest(seed.to_le_bytes()))
        .collect::<Vec<_>>();
    let record = |id: &str, turn: u64| {
        let mut log = bundle(&scope, id, turn, vec![]);
        log.call = None;
        let raw = |model: &str| {
            Some(RawExchange {
                request: Some(RawBody {
                    bytes: [model.as_bytes(), &history, id.as_bytes()].concat(),
                    complete: true,
                }),
                response: Some(RawBody {
                    bytes: b"ok".to_vec(),
                    complete: true,
                }),
            })
        };
        log.request.raw = raw("alias");
        log.attempts[0].raw = raw("provider/model");
        log
    };
    let last = record("last", 2);
    db.ingest(vec![record("first", 1), last.clone()]).await?;
    db.ingest(vec![last.clone()]).await?;
    let stats = db.storage_stats().await?;
    assert!(stats.blob_original_bytes * 2 < stats.blob_referenced_bytes);
    assert_eq!(db.prune("owner", 2, 10).await?, 1);
    db.checkpoint().await?;
    assert_eq!(db.bundles("owner", RequestQuery::default()).await?, [last]);
    db.verify().await?;

    // Each remaining chunk is valid, but the full request digest must still fail.
    sqlx::query("DELETE FROM request_chunks WHERE attempt=0 AND position=1")
        .execute(&mut inspect(&path).await?)
        .await?;
    assert!(matches!(
        db.exchange_body("owner", "last", Some(0), BodyPart::Request)
            .await,
        Err(Error::Invalid("request body integrity mismatch"))
    ));
    assert_eq!(
        db.exchange_body("owner", "last", Some(0), BodyPart::Response)
            .await?
            .unwrap()
            .bytes,
        b"ok"
    );
    assert!(db.request_metadata("owner", "last").await?.is_some());
    assert!(db.verify().await.is_err());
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

    let mut rows = Vec::new();
    let mut pending = Some(extra);
    store
        .visit_session_attempt_requests("owner", "chat", async |mut capture| {
            if let Some(extra) = pending.take() {
                store.ingest(vec![extra]).await?;
            }
            let (_, body) = capture.read().await?;
            assert_eq!(body.bytes, capture.request_id.as_bytes());
            rows.push((capture.request_id.to_owned(), capture.ordinal));
            Ok(())
        })
        .await?;
    let expected: Vec<_> = ["a", "b"]
        .into_iter()
        .flat_map(|id| (0..300).map(move |ordinal| (id.to_owned(), ordinal)))
        .collect();
    assert_eq!(rows, expected);
    assert!(store.request("owner", "c").await?.is_some());
    Ok(())
}
